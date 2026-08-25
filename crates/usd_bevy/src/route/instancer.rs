//! PointInstancer route (PLAN P4, in-repo): `UsdGeomPointInstancer` → one
//! child entity per instance, sharing the prototype's baked mesh.
//!
//! This is *point* instancing (an explicit position/orientation/scale table),
//! distinct from USD native scenegraph instancing (which is openusd-blocked).
//! Instances are spawned as children of the instancer entity, each carrying a
//! [`UsdInstance`] marker so a reproject can clear the previous batch. All
//! instances of one prototype share the same `Mesh`/`StandardMaterial` handles
//! (baked once per project), so N instances cost one mesh in memory.
//!
//! A prototype may be a `Mesh` or any prim grouping meshes below it (an
//! `Xform`/`Scope` wrapper is what DCC exports and hand-authored prototype
//! libraries usually produce), so baking walks the prototype's subtree.

use std::collections::HashMap;

use bevy::prelude::*;

use super::{PrimRoute, RouteCtx};
use crate::read::geom::{ReadPointInstancer, read_point_instancer};
use openusd::schemas::geom::PointInstancer;
use openusd::sdf::{Path, Value};

/// Instance indices marked invisible via the schema's `invisibleIds`.
fn invisible_ids(ctx: &RouteCtx) -> bevy::platform::collections::HashSet<i64> {
    let mut set = bevy::platform::collections::HashSet::default();
    if let Ok(Some(pi)) = PointInstancer::get(ctx.stage, ctx.path.clone()) {
        match pi.invisible_ids_attr().get::<Value>() {
            Ok(Some(Value::Int64Vec(v))) => set.extend(v),
            Ok(Some(Value::IntVec(v))) => set.extend(v.into_iter().map(i64::from)),
            _ => {}
        }
    }
    set
}

/// One mesh baked out of a prototype: the shared render handles plus the mesh's
/// transform relative to the prototype root.
///
/// `pub(crate)` so [`cache::PrototypeCache`](super::cache::PrototypeCache) can
/// hold a baked list; the bake itself stays private to this module.
#[derive(Clone)]
pub(crate) struct ProtoPart {
    local: Transform,
    mesh: Handle<Mesh>,
    material: Handle<StandardMaterial>,
}

/// Marker on entities spawned for a PointInstancer instance.
#[derive(Component, Debug, Clone, Copy, Default)]
pub struct UsdInstance;

/// Maps a `PointInstancer` prim to per-instance child entities.
pub struct PointInstancerRoute;

fn instance_transform(read: &ReadPointInstancer, i: usize) -> Transform {
    let t = read.positions[i];
    let mut xf = Transform::from_translation(Vec3::from_array(t));
    if let Some(o) = read.orientations.get(i) {
        // read_quat_array yields [w, x, y, z]; bevy is xyzw.
        xf.rotation = Quat::from_xyzw(o[1], o[2], o[3], o[0]);
    }
    if let Some(s) = read.scales.get(i) {
        xf.scale = Vec3::from_array(*s);
    }
    xf
}

impl PointInstancerRoute {
    /// Despawn instance children this route spawned on a previous project, so a
    /// reproject doesn't stack duplicate batches.
    fn clear_instances(world: &mut World, entity: Entity) {
        let existing: Vec<Entity> = world
            .get::<Children>(entity)
            .map(|c| c.iter().collect())
            .unwrap_or_default();
        for child in existing {
            if world.get::<UsdInstance>(child).is_some() {
                world.entity_mut(child).despawn();
            }
        }
    }
}

impl PrimRoute for PointInstancerRoute {
    fn matches(&self, ctx: &RouteCtx) -> bool {
        ctx.type_name.as_deref() == Some("PointInstancer")
    }

    fn project(&self, ctx: &RouteCtx, world: &mut World, entity: Entity) {
        let Ok(Some(read)) = read_point_instancer(ctx.stage, ctx.path) else {
            return;
        };
        Self::clear_instances(world, entity);

        // Honor `invisibleIds` (read through the geom schema): those instances
        // are culled entirely.
        let invisible = invisible_ids(ctx);

        let have_assets = world.get_resource::<Assets<Mesh>>().is_some()
            && world.get_resource::<Assets<StandardMaterial>>().is_some();

        // Bake every prototype once up front; instances then share the handles.
        let protos: Vec<std::sync::Arc<Vec<ProtoPart>>> = if have_assets {
            (0..read.prototypes.len())
                .map(|idx| bake_prototype(ctx, world, &read, idx))
                .collect()
        } else {
            Vec::new()
        };

        for i in 0..read.positions.len() {
            if invisible.contains(&(i as i64)) {
                continue;
            }
            let xf = instance_transform(&read, i);
            let proto_idx = read.proto_indices.get(i).copied().unwrap_or(0) as usize;
            let parts = protos
                .get(proto_idx)
                .map(|p| p.as_slice())
                .unwrap_or_default();

            let instance = world
                .spawn((UsdInstance, xf, Visibility::default(), ChildOf(entity)))
                .id();
            attach_parts(world, instance, parts);
        }
    }
}

/// Attach a prototype's baked geometry to one instance entity.
///
/// A lone mesh sitting at the prototype root goes straight onto the instance
/// entity, so the common case (a prototype that *is* a `Mesh`) still costs one
/// entity per instance. Anything else — several meshes, or one under a transform
/// — gets a child per mesh so each keeps its own placement.
fn attach_parts(world: &mut World, instance: Entity, parts: &[ProtoPart]) {
    if let [part] = parts
        && part.local == Transform::IDENTITY
    {
        world.entity_mut(instance).insert((
            Mesh3d(part.mesh.clone()),
            MeshMaterial3d(part.material.clone()),
        ));
        return;
    }
    for part in parts {
        world.spawn((
            part.local,
            Mesh3d(part.mesh.clone()),
            MeshMaterial3d(part.material.clone()),
            Visibility::default(),
            ChildOf(instance),
        ));
    }
}

/// Depth bound on the prototype subtree walk, so a pathologically deep
/// prototype can't blow the stack.
const MAX_PROTO_DEPTH: usize = 8;

/// Bake every mesh in the prototype at `proto_idx` into shared handles. Empty
/// when the prototype path resolves to nothing renderable.
///
/// The prototype root's *own* transform is deliberately not applied: the
/// instance's `positions`/`orientations`/`scales` are what place the prototype,
/// so folding the root's xform in on top would transform it twice.
fn bake_prototype(
    ctx: &RouteCtx,
    world: &mut World,
    read: &ReadPointInstancer,
    proto_idx: usize,
) -> std::sync::Arc<Vec<ProtoPart>> {
    let Some(proto_path) = read.prototypes.get(proto_idx) else {
        return std::sync::Arc::new(Vec::new());
    };
    // Prototypes are shared by definition, and a library is usually scattered
    // by many instancers at once — so the walk below is memoized on the
    // prototype's path and only re-run when that subtree actually changes.
    let parts = super::cache::cached_prototype(world, proto_path.as_str(), ctx.time, |world| {
        let mut walk = Walk::default();
        collect_parts(ctx, world, proto_path, Transform::IDENTITY, 0, &mut walk);
        (walk.parts, walk.reads)
    });
    if parts.is_empty() {
        bevy::log::warn!(
            target: "usd_bevy::route::instancer",
            "{}: prototype {} holds no mesh — its instances draw nothing",
            ctx.prim_str(),
            proto_path.as_str()
        );
    }
    parts
}

/// What one prototype walk produced: the parts, and every prim it looked at.
///
/// The reads are what lets the bake be cached — see
/// [`PrototypeCache::invalidate`](super::cache::PrototypeCache::invalidate).
/// They are recorded here rather than derived from the prototype's path
/// because the walk leaves that subtree: a nested `PointInstancer` sends it
/// off to wherever *its* prototypes live.
#[derive(Default)]
struct Walk {
    parts: Vec<ProtoPart>,
    reads: std::collections::HashSet<String>,
    /// The render handles each visited prim baked to, so a prim reached more
    /// than once in a single walk is read and rebuilt once.
    ///
    /// A nested `PointInstancer` is why this pays: the walk descends into it
    /// *per instance*, so one shoot prototype scattered a dozen times along a
    /// cordon used to be read out of USD and rebuilt into a `Mesh` a dozen
    /// times over, differing only in the transform composed on the way down.
    /// `None` records "visited, has no mesh" so a bare `Xform` isn't re-probed
    /// either.
    baked: HashMap<String, Option<(Handle<Mesh>, Handle<StandardMaterial>)>>,
}

/// Bake `prim`'s mesh (if it has one), then recurse into its children,
/// composing local transforms on the way down.
fn collect_parts(
    ctx: &RouteCtx,
    world: &mut World,
    prim: &Path,
    local: Transform,
    depth: usize,
    out: &mut Walk,
) {
    out.reads.insert(prim.as_str().to_string());
    let handles = match out.baked.get(prim.as_str()) {
        Some(hit) => hit.clone(),
        None => {
            let built = match crate::read::geom::read_mesh(ctx.stage, prim) {
                Ok(Some(mesh_read)) => {
                    let mesh = super::cache::intern_mesh(world, crate::mesh::mesh_from_usd(&mesh_read));
                    // A prototype is baked here rather than projected as its own
                    // entity, so it never reaches the geometry route — this is the
                    // only place its `doubleSided` can be honoured. A flat
                    // prototype (a leaf, a card) is exactly what an instancer
                    // scatters most of, and single-sided it vanishes from behind.
                    let material =
                        super::cache::placeholder_material(world, mesh_read.double_sided);
                    Some((mesh, material))
                }
                _ => None,
            };
            out.baked.insert(prim.as_str().to_string(), built.clone());
            built
        }
    };
    if let Some((mesh, material)) = handles {
        out.parts.push(ProtoPart {
            local,
            mesh,
            material,
        });
    }
    if depth >= MAX_PROTO_DEPTH {
        return;
    }
    // A prototype that is itself a PointInstancer (or holds one) has no mesh
    // children — the instances live in arrays. Expand them here or nested
    // scatter (shoots on a vine, etc.) draws nothing.
    if let Ok(Some(nested)) = crate::read::geom::read_point_instancer(ctx.stage, prim) {
        for i in 0..nested.positions.len() {
            let xf = instance_transform(&nested, i);
            let proto_idx = nested.proto_indices.get(i).copied().unwrap_or(0) as usize;
            let Some(proto_path) = nested.prototypes.get(proto_idx) else {
                continue;
            };
            collect_parts(ctx, world, proto_path, local * xf, depth + 1, out);
        }
        return;
    }
    let Ok(children) = ctx.stage.prim(prim.clone()).children() else {
        return;
    };
    for child in children {
        let child_local = local * super::xform::local_transform_at(ctx.stage, child.path(), ctx.time);
        collect_parts(ctx, world, child.path(), child_local, depth + 1, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::live::{LiveStage, PrimEntities, project_stage};
    use crate::route::SchemaRegistry;
    use openusd::sdf::Value;
    use openusd::usd::Stage;

    #[test]
    fn point_instancer_spawns_instance_entities() {
        let stage = Stage::builder().in_memory("pi.usda").unwrap();
        stage
            .define_prim("/PI")
            .unwrap()
            .set_type_name("PointInstancer")
            .unwrap();
        stage
            .create_attribute("/PI.positions", "point3f[]")
            .unwrap()
            .set(Value::Vec3fVec(vec![
                [0.0, 0.0, 0.0].into(),
                [5.0, 0.0, 0.0].into(),
                [0.0, 5.0, 0.0].into(),
            ]))
            .unwrap();
        stage
            .create_attribute("/PI.protoIndices", "int[]")
            .unwrap()
            .set(Value::IntVec(vec![0, 0, 0]))
            .unwrap();

        let live = LiveStage::new(stage);
        let mut world = World::new();
        world.insert_resource(SchemaRegistry::builtin());
        let mut map = PrimEntities::default();
        project_stage(&mut world, &live, &mut map);

        let pi = map.entity("/PI").unwrap();
        let children: Vec<Entity> = world
            .get::<Children>(pi)
            .map(|c| c.iter().collect())
            .unwrap_or_default();
        let instances: Vec<Entity> = children
            .into_iter()
            .filter(|e| world.get::<UsdInstance>(*e).is_some())
            .collect();
        assert_eq!(instances.len(), 3, "one child entity per instance");

        // Second instance sits at (5,0,0).
        let at_5 = instances.iter().any(|e| {
            world
                .get::<Transform>(*e)
                .map(|t| (t.translation.x - 5.0).abs() < 1e-4)
                .unwrap_or(false)
        });
        assert!(at_5, "instance transform placed from positions");
    }

    #[test]
    fn reproject_clears_previous_instances() {
        let stage = Stage::builder().in_memory("pi2.usda").unwrap();
        stage
            .define_prim("/PI")
            .unwrap()
            .set_type_name("PointInstancer")
            .unwrap();
        stage
            .create_attribute("/PI.positions", "point3f[]")
            .unwrap()
            .set(Value::Vec3fVec(vec![[0.0, 0.0, 0.0].into()]))
            .unwrap();
        stage
            .create_attribute("/PI.protoIndices", "int[]")
            .unwrap()
            .set(Value::IntVec(vec![0]))
            .unwrap();
        let live = LiveStage::new(stage);
        let mut world = World::new();
        world.insert_resource(SchemaRegistry::builtin());
        let mut map = PrimEntities::default();
        project_stage(&mut world, &live, &mut map);
        let pi = map.entity("/PI").unwrap();

        // Re-run the route (as a resync would) and confirm no duplication.
        let registry = SchemaRegistry::builtin();
        let p = openusd::sdf::path("/PI").unwrap();
        registry.patch_prim(&live.stage, &p, &mut world, pi, &[]);

        let instances = world
            .get::<Children>(pi)
            .map(|c| {
                c.iter()
                    .filter(|e| world.get::<UsdInstance>(*e).is_some())
                    .count()
            })
            .unwrap_or(0);
        assert_eq!(instances, 1, "reproject cleared and rebuilt, no stacking");
    }

    /// Author a unit triangle `Mesh` at `path`.
    fn tri_mesh(stage: &Stage, path: &str) {
        stage.define_prim(path).unwrap().set_type_name("Mesh").unwrap();
        stage
            .create_attribute(format!("{path}.points").as_str(), "point3f[]")
            .unwrap()
            .set(Value::Vec3fVec(vec![
                [0.0, 0.0, 0.0].into(),
                [1.0, 0.0, 0.0].into(),
                [0.0, 1.0, 0.0].into(),
            ]))
            .unwrap();
        stage
            .create_attribute(format!("{path}.faceVertexCounts").as_str(), "int[]")
            .unwrap()
            .set(Value::IntVec(vec![3]))
            .unwrap();
        stage
            .create_attribute(format!("{path}.faceVertexIndices").as_str(), "int[]")
            .unwrap()
            .set(Value::IntVec(vec![0, 1, 2]))
            .unwrap();
    }

    /// A `PointInstancer` with `prototypes = [proto]`, instanced twice.
    fn instancer_over(stage: &Stage, proto: &str) {
        stage.define_prim("/PI").unwrap().set_type_name("PointInstancer").unwrap();
        stage
            .create_relationship("/PI.prototypes")
            .unwrap()
            .add_target(openusd::sdf::path(proto).unwrap())
            .unwrap();
        stage
            .create_attribute("/PI.positions", "point3f[]")
            .unwrap()
            .set(Value::Vec3fVec(vec![
                [0.0, 0.0, 0.0].into(),
                [5.0, 0.0, 0.0].into(),
            ]))
            .unwrap();
        stage
            .create_attribute("/PI.protoIndices", "int[]")
            .unwrap()
            .set(Value::IntVec(vec![0, 0]))
            .unwrap();
    }

    /// A world with the render assets present, so prototypes actually bake.
    fn render_world() -> World {
        let mut world = World::new();
        world.insert_resource(Assets::<Mesh>::default());
        world.insert_resource(Assets::<StandardMaterial>::default());
        world.insert_resource(SchemaRegistry::builtin());
        world
    }

    fn instances_of(world: &World, instancer: Entity) -> Vec<Entity> {
        world
            .get::<Children>(instancer)
            .map(|c| {
                c.iter()
                    .filter(|e| world.get::<UsdInstance>(*e).is_some())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// A prototype that is an `Xform` grouping meshes — not a `Mesh` itself —
    /// must still draw: every mesh in the subtree is baked, and each keeps its
    /// transform relative to the prototype root.
    #[test]
    fn xform_prototype_bakes_its_whole_subtree() {
        let stage = Stage::builder().in_memory("pi_xform.usda").unwrap();
        stage.define_prim("/Proto").unwrap().set_type_name("Xform").unwrap();
        tri_mesh(&stage, "/Proto/Trunk");
        tri_mesh(&stage, "/Proto/Branch");
        // Offset one of the two meshes inside the prototype.
        stage
            .create_attribute("/Proto/Branch.xformOp:translate", "double3")
            .unwrap()
            .set(Value::Vec3d([0.0, 2.0, 0.0].into()))
            .unwrap();
        stage
            .create_attribute("/Proto/Branch.xformOpOrder", "token[]")
            .unwrap()
            .set(Value::TokenVec(vec!["xformOp:translate".into()]))
            .unwrap();
        instancer_over(&stage, "/Proto");

        let live = LiveStage::new(stage);
        let mut world = render_world();
        let mut map = PrimEntities::default();
        project_stage(&mut world, &live, &mut map);

        let instances = instances_of(&world, map.entity("/PI").unwrap());
        assert_eq!(instances.len(), 2, "one entity per instance");

        for instance in instances {
            let mut ys: Vec<f32> = world
                .get::<Children>(instance)
                .expect("mesh children spawned under the instance")
                .iter()
                .filter(|e| world.get::<Mesh3d>(*e).is_some())
                .map(|e| world.get::<Transform>(e).unwrap().translation.y)
                .collect();
            ys.sort_by(f32::total_cmp);
            assert_eq!(ys.len(), 2, "both prototype meshes baked, got {ys:?}");
            assert!(
                ys[0].abs() < 1e-4 && (ys[1] - 2.0).abs() < 1e-4,
                "each mesh keeps its prototype-relative transform, got {ys:?}"
            );
        }
    }

    /// A prototype that *contains* a PointInstancer (vine wood + instanced
    /// shoots) must still draw the nested instances, not just the mesh children.
    #[test]
    fn nested_point_instancer_in_a_prototype_is_baked() {
        let stage = Stage::builder().in_memory("pi_nested.usda").unwrap();
        stage.define_prim("/Proto").unwrap().set_type_name("Xform").unwrap();
        tri_mesh(&stage, "/Proto/Wood");
        tri_mesh(&stage, "/Leaf");
        stage
            .define_prim("/Proto/Leaves")
            .unwrap()
            .set_type_name("PointInstancer")
            .unwrap();
        stage
            .create_relationship("/Proto/Leaves.prototypes")
            .unwrap()
            .add_target(openusd::sdf::path("/Leaf").unwrap())
            .unwrap();
        stage
            .create_attribute("/Proto/Leaves.positions", "point3f[]")
            .unwrap()
            .set(Value::Vec3fVec(vec![
                [0.0, 1.0, 0.0].into(),
                [0.0, 2.0, 0.0].into(),
            ]))
            .unwrap();
        stage
            .create_attribute("/Proto/Leaves.protoIndices", "int[]")
            .unwrap()
            .set(Value::IntVec(vec![0, 0]))
            .unwrap();
        instancer_over(&stage, "/Proto");

        let live = LiveStage::new(stage);
        let mut world = render_world();
        let mut map = PrimEntities::default();
        project_stage(&mut world, &live, &mut map);

        let instances = instances_of(&world, map.entity("/PI").unwrap());
        assert_eq!(instances.len(), 2, "one entity per outer instance");
        for instance in instances {
            let mut ys: Vec<f32> = world
                .get::<Children>(instance)
                .expect("wood + nested instances spawned under the instance")
                .iter()
                .filter(|e| world.get::<Mesh3d>(*e).is_some())
                .map(|e| world.get::<Transform>(e).unwrap().translation.y)
                .collect();
            ys.sort_by(f32::total_cmp);
            assert_eq!(ys.len(), 3, "wood plus two nested leaves, got {ys:?}");
            assert!(
                ys[0].abs() < 1e-4 && (ys[1] - 1.0).abs() < 1e-4 && (ys[2] - 2.0).abs() < 1e-4,
                "nested instances keep their positions, got {ys:?}"
            );
        }
    }

    /// The single-`Mesh` prototype case keeps its geometry on the instance
    /// entity itself — no wrapper child, so N instances stay N entities.
    #[test]
    fn mesh_prototype_stays_on_the_instance_entity() {
        let stage = Stage::builder().in_memory("pi_mesh.usda").unwrap();
        tri_mesh(&stage, "/Proto");
        instancer_over(&stage, "/Proto");

        let live = LiveStage::new(stage);
        let mut world = render_world();
        let mut map = PrimEntities::default();
        project_stage(&mut world, &live, &mut map);

        let instances = instances_of(&world, map.entity("/PI").unwrap());
        assert_eq!(instances.len(), 2, "one entity per instance");
        for instance in &instances {
            assert!(
                world.get::<Mesh3d>(*instance).is_some(),
                "mesh sits directly on the instance entity"
            );
            assert!(
                world.get::<Children>(*instance).is_none(),
                "no extra child entity for a plain mesh prototype"
            );
        }
        // Both instances share one interned mesh.
        let a = world.get::<Mesh3d>(instances[0]).unwrap().0.clone();
        let b = world.get::<Mesh3d>(instances[1]).unwrap().0.clone();
        assert_eq!(a, b, "instances share one mesh handle");
    }

    #[test]
    fn invisible_ids_are_culled() {
        let stage = Stage::builder().in_memory("pi3.usda").unwrap();
        stage
            .define_prim("/PI")
            .unwrap()
            .set_type_name("PointInstancer")
            .unwrap();
        stage
            .create_attribute("/PI.positions", "point3f[]")
            .unwrap()
            .set(Value::Vec3fVec(vec![
                [0.0, 0.0, 0.0].into(),
                [1.0, 0.0, 0.0].into(),
                [2.0, 0.0, 0.0].into(),
            ]))
            .unwrap();
        stage
            .create_attribute("/PI.protoIndices", "int[]")
            .unwrap()
            .set(Value::IntVec(vec![0, 0, 0]))
            .unwrap();
        // Hide instance index 1.
        stage
            .create_attribute("/PI.invisibleIds", "int64[]")
            .unwrap()
            .set(Value::Int64Vec(vec![1]))
            .unwrap();

        let live = LiveStage::new(stage);
        let mut world = World::new();
        world.insert_resource(SchemaRegistry::builtin());
        let mut map = PrimEntities::default();
        project_stage(&mut world, &live, &mut map);
        let pi = map.entity("/PI").unwrap();
        let count = world
            .get::<Children>(pi)
            .map(|c| {
                c.iter()
                    .filter(|e| world.get::<UsdInstance>(*e).is_some())
                    .count()
            })
            .unwrap_or(0);
        assert_eq!(count, 2, "the invisible instance was culled (3 → 2)");
    }

    // ─── Prototype cache ────────────────────────────────────────────
    //
    // A bake is memoized across projections, so what these check is the pair
    // of ways that can go wrong: serving a stale bake after the geometry
    // behind it moved, and dropping a live one for a change that had nothing
    // to do with it (which costs nothing but correctness — it just re-walks
    // the library on every frame, which is what the cache exists to stop).

    use crate::live::apply_changes;
    use crate::route::cache::{PlaceholderMaterials, ProjectionCache, PrototypeCache};

    /// `/PI` scatters `/Proto`, which holds a mesh of its own *and* a nested
    /// instancer drawing `/Leaf` — so the prototype's bake depends on a prim
    /// outside its own subtree. `/Elsewhere` is the unrelated corner of the
    /// stage an edit can be made in.
    fn nested_prototype_stage() -> Stage {
        let stage = Stage::builder().in_memory("proto_cache.usda").unwrap();
        tri_mesh(&stage, "/Leaf");
        stage.define_prim("/Proto").unwrap().set_type_name("Xform").unwrap();
        tri_mesh(&stage, "/Proto/Wood");
        stage
            .define_prim("/Proto/Leaves")
            .unwrap()
            .set_type_name("PointInstancer")
            .unwrap();
        stage
            .create_relationship("/Proto/Leaves.prototypes")
            .unwrap()
            .add_target(openusd::sdf::path("/Leaf").unwrap())
            .unwrap();
        stage
            .create_attribute("/Proto/Leaves.positions", "point3f[]")
            .unwrap()
            .set(Value::Vec3fVec(vec![
                [0.0, 1.0, 0.0].into(),
                [0.0, 2.0, 0.0].into(),
            ]))
            .unwrap();
        stage
            .create_attribute("/Proto/Leaves.protoIndices", "int[]")
            .unwrap()
            .set(Value::IntVec(vec![0, 0]))
            .unwrap();
        instancer_over(&stage, "/Proto");
        stage.define_prim("/Elsewhere").unwrap().set_type_name("Xform").unwrap();
        stage
    }

    /// [`render_world`] plus the opt-in caches, which is what an app running
    /// [`crate::UsdPlugin`] has.
    fn caching_world() -> World {
        let mut world = render_world();
        world.insert_resource(ProjectionCache::default());
        world.insert_resource(PrototypeCache::default());
        world.insert_resource(PlaceholderMaterials::default());
        world
    }

    /// Rewrite `path` as a two-triangle mesh, so a re-bake is visible as a
    /// vertex count rather than a coordinate the projection may rotate.
    ///
    /// Removed and redefined rather than re-authored in place, because that is
    /// the shape of edit an element makes — it owns a prim subtree and
    /// rewrites it from scratch — and it is the shape that resyncs, which is
    /// what makes an instancer scattering the prim re-project at all. (An
    /// in-place attribute edit reaches the mesh prim's own entity but not the
    /// instancers drawing it; that gap predates this cache and is untouched by
    /// it.)
    fn widen_mesh(stage: &Stage, path: &str) {
        crate::authoring::remove_prim(stage, path).unwrap();
        stage.define_prim(path).unwrap().set_type_name("Mesh").unwrap();
        stage
            .create_attribute(format!("{path}.points").as_str(), "point3f[]")
            .unwrap()
            .set(Value::Vec3fVec(vec![
                [0.0, 0.0, 0.0].into(),
                [1.0, 0.0, 0.0].into(),
                [0.0, 1.0, 0.0].into(),
                [1.0, 1.0, 0.0].into(),
            ]))
            .unwrap();
        stage
            .create_attribute(format!("{path}.faceVertexCounts").as_str(), "int[]")
            .unwrap()
            .set(Value::IntVec(vec![3, 3]))
            .unwrap();
        stage
            .create_attribute(format!("{path}.faceVertexIndices").as_str(), "int[]")
            .unwrap()
            .set(Value::IntVec(vec![0, 1, 2, 1, 3, 2]))
            .unwrap();
    }

    /// Vertex counts of every mesh drawn under `instancer`'s instances, sorted.
    fn drawn_vertex_counts(world: &mut World, instancer: Entity) -> Vec<usize> {
        let mut handles: Vec<Handle<Mesh>> = Vec::new();
        let mut stack: Vec<Entity> = instances_of(world, instancer);
        while let Some(e) = stack.pop() {
            if let Some(m) = world.get::<Mesh3d>(e) {
                handles.push(m.0.clone());
            }
            if let Some(children) = world.get::<Children>(e) {
                stack.extend(children.iter());
            }
        }
        let meshes = world.resource::<Assets<Mesh>>();
        let mut counts: Vec<usize> = handles
            .iter()
            .map(|h| meshes.get(h).expect("baked mesh is live").count_vertices())
            .collect();
        counts.sort_unstable();
        counts
    }

    /// The three ways a cached bake has to behave, driven through the same
    /// stage: an edit inside the prototype rebuilds it, an edit to a prim the
    /// prototype only *reaches* (the nested instancer's own prototype)
    /// rebuilds it too, and an edit elsewhere leaves it alone.
    ///
    /// The third is the one with teeth. A namespace edit is reported against
    /// every ancestor of the edited prim, so defining `/Elsewhere/Child`
    /// notifies `/` as well — and an invalidation rule that reads that as "the
    /// subtree below me changed" drops every bake on the stage, on every
    /// frame, which is exactly the behaviour the cache was added to remove.
    #[test]
    fn a_cached_bake_follows_what_it_read() {
        // (what to edit, whether the /Proto bake must be dropped)
        for (edit, rebakes) in [
            ("/Proto/Wood", true),
            ("/Leaf", true),
            ("/Elsewhere/Child", false),
        ] {
            let live = LiveStage::new(nested_prototype_stage());
            let mut world = caching_world();
            let mut map = PrimEntities::default();
            project_stage(&mut world, &live, &mut map);

            let pi = map.entity("/PI").unwrap();
            assert_eq!(
                drawn_vertex_counts(&mut world, pi),
                vec![3; 6],
                "{edit}: two instances x (wood + two leaves), all triangles"
            );
            let baked = world.resource::<PrototypeCache>().len();
            assert!(baked > 0, "{edit}: the prototype walk was cached");

            if rebakes {
                widen_mesh(&live.stage, edit);
            } else {
                live.stage.define_prim(edit).unwrap().set_type_name("Xform").unwrap();
            }
            apply_changes(&mut world, &live, &mut map);

            let counts = drawn_vertex_counts(&mut world, pi);
            if rebakes {
                assert!(
                    counts.contains(&4),
                    "{edit}: the widened mesh reached the instances, got {counts:?}"
                );
            } else {
                assert_eq!(
                    counts,
                    vec![3; 6],
                    "{edit}: an unrelated edit changes nothing"
                );
                assert_eq!(
                    world.resource::<PrototypeCache>().len(),
                    baked,
                    "{edit}: ...and keeps every bake, ancestor notices included"
                );
            }
        }
    }

    /// One prototype scattered by two instancers is walked once: the second
    /// instancer takes the first's bake. Without that, a library shared across
    /// a scene costs one full walk per instancer per frame.
    #[test]
    fn instancers_sharing_a_prototype_share_its_bake() {
        let stage = nested_prototype_stage();
        // A second instancer over the same prototype.
        stage.define_prim("/PI2").unwrap().set_type_name("PointInstancer").unwrap();
        stage
            .create_relationship("/PI2.prototypes")
            .unwrap()
            .add_target(openusd::sdf::path("/Proto").unwrap())
            .unwrap();
        stage
            .create_attribute("/PI2.positions", "point3f[]")
            .unwrap()
            .set(Value::Vec3fVec(vec![[9.0, 0.0, 0.0].into()]))
            .unwrap();
        stage
            .create_attribute("/PI2.protoIndices", "int[]")
            .unwrap()
            .set(Value::IntVec(vec![0]))
            .unwrap();

        let live = LiveStage::new(stage);
        let mut world = caching_world();
        let mut map = PrimEntities::default();
        project_stage(&mut world, &live, &mut map);

        // One entry for `/Proto`, however many instancers asked for it.
        let cached = world.resource::<PrototypeCache>().len();
        assert!(
            cached <= 2,
            "`/Proto` and the nested `/Leaf` are the only bakes, got {cached}"
        );
        // Both instancers drew it, from the same handles.
        for path in ["/PI", "/PI2"] {
            let counts = drawn_vertex_counts(&mut world, map.entity(path).unwrap());
            assert!(
                counts.iter().all(|c| *c == 3) && !counts.is_empty(),
                "{path} drew the prototype, got {counts:?}"
            );
        }
    }
}
