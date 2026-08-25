//! Schema routing registry (RETHINK §12 / PLAN P1).
//!
//! The single contract that maps a composed USD prim to the components on its
//! projected Bevy entity. Every projection path — initial [`project_stage`],
//! incremental `changed_info` patching, and full `resynced` reconcile (all in
//! [`crate::live`]) — routes through here instead of hardcoding
//! transform/visibility/mesh handling.
//!
//! A [`PrimRoute`] is one prim-schema → component-set mapping. Built-in routes
//! cover the typed schemas ([`xform`], [`geom`] — Xform/Mesh/Visibility); the
//! reflect route ([`reflect`]) makes *any* registered `Reflect` component
//! authorable from USD via `bevy:`-namespaced attributes, with sparse
//! per-field patch semantics (USD's answer to BSN's `TemplatePatch`).
//!
//! USD composition does the opinion merging (LIVERPS in openusd); a route only
//! ever reads the *already-composed* value and writes it onto the entity. The
//! stage is the source of truth; entities are a projection.

pub mod audio;
pub mod cache;
pub mod camera;
pub mod coverage;
pub mod curves;
pub mod dome;
pub mod geom;
pub mod instancer;
pub mod light;
pub mod points;
pub mod material;
pub mod payload;
pub mod physics;
pub mod reflect;
pub mod shapes;
pub mod skel;
pub mod xform;

use std::sync::Arc;

use bevy::ecs::resource::Resource;
use bevy::ecs::world::World;
use bevy::pbr::StandardMaterial;
use bevy::prelude::Entity;
use openusd::sdf::Path;
use openusd::usd::Stage;

/// The current time to resolve animated attributes at. A plain `Resource`;
/// `current` is a USD time code. Set it (scrub / play) and the reprojection
/// loop resamples animated prims at that time. Absent ⇒ default (static) time.
#[derive(bevy::ecs::resource::Resource, Debug, Clone, Copy, Default)]
pub struct StageTime {
    /// The current USD time code.
    pub current: f64,
}

/// Which USD `purpose` classes are displayed (PLAN Phase A). `default` (and any
/// unrecognized token) is always shown; the three optional classes are toggles.
///
/// The interactive default matches USD's convention: show `proxy` (the
/// lightweight stand-in) and hide `render` (the final-quality twin) so that an
/// asset authoring both doesn't draw duplicated geometry, and hide `guide`
/// (viewport annotations). Flip these to switch a viewport to render-quality or
/// to reveal guides. Changing the resource reprojects visibility.
#[derive(bevy::ecs::resource::Resource, Debug, Clone, Copy, PartialEq, Eq)]
pub struct DisplayPurposes {
    /// Show `purpose = "render"` prims (final-quality twins). Off interactively.
    pub render: bool,
    /// Show `purpose = "proxy"` prims (lightweight stand-ins). On by default.
    pub proxy: bool,
    /// Show `purpose = "guide"` prims (annotations). Off by default.
    pub guide: bool,
}

impl Default for DisplayPurposes {
    fn default() -> Self {
        Self {
            render: false,
            proxy: true,
            guide: false,
        }
    }
}

impl DisplayPurposes {
    /// Whether a prim with the given effective `purpose` should be displayed.
    pub fn shows(&self, purpose: &str) -> bool {
        match purpose {
            "render" => self.render,
            "proxy" => self.proxy,
            "guide" => self.guide,
            // `default` and any unrecognized token are always shown.
            _ => true,
        }
    }
}

/// What a [`PrimRoute`] needs to read the stage for one prim. Built once per
/// prim per projection/patch and shared across every route, so the composed
/// `typeName` is read a single time.
pub struct RouteCtx<'a> {
    /// The live stage (source of truth).
    pub stage: &'a Stage,
    /// The composed absolute prim path.
    pub path: &'a Path,
    /// The prim's composed `typeName` (`"Mesh"`, `"Xform"`, …), if any.
    pub type_name: Option<String>,
    /// The time code to resolve animated attributes at (`None` = default time).
    pub time: Option<f64>,
}

impl<'a> RouteCtx<'a> {
    /// Build a context for `path` at the default (static) time.
    pub fn new(stage: &'a Stage, path: &'a Path) -> Self {
        Self::at(stage, path, None)
    }

    /// Build a context for `path`, resolving animated attributes at `time`.
    pub fn at(stage: &'a Stage, path: &'a Path, time: Option<f64>) -> Self {
        let type_name = stage
            .prim(path.clone())
            .type_name()
            .ok()
            .flatten()
            .map(|t| t.as_str().to_string());
        Self {
            stage,
            path,
            type_name,
            time,
        }
    }

    /// The prim path as a string.
    pub fn prim_str(&self) -> &str {
        self.path.as_str()
    }
}

/// One prim-schema → component mapping. Object-safe so routes can be boxed and
/// stored heterogeneously in the [`SchemaRegistry`].
///
/// Application has two tiers:
/// * [`project`](PrimRoute::project) — full application, run on the initial
///   projection and whenever the prim is `resynced` (composition restructured).
/// * [`patch`](PrimRoute::patch) — sparse in-place update, run on
///   `changed_info` with the set of property names that changed. Defaults to
///   [`project`](PrimRoute::project) for routes that can't refine.
pub trait PrimRoute: Send + Sync + 'static {
    /// Does this route apply to the prim? Cheap check off [`RouteCtx`]
    /// (`typeName`, applied API schema, or attribute-namespace presence).
    fn matches(&self, ctx: &RouteCtx) -> bool;

    /// Full application onto `entity` (fresh or being reconciled). Should be
    /// idempotent: inserting-or-overwriting the components it owns.
    fn project(&self, ctx: &RouteCtx, world: &mut World, entity: Entity);

    /// Sparse application given the property names that changed on this prim.
    /// Routes should ignore changes to properties they don't own. The default
    /// re-runs [`project`](PrimRoute::project).
    fn patch(&self, ctx: &RouteCtx, world: &mut World, entity: Entity, _changed: &[&str]) {
        self.project(ctx, world, entity);
    }
}

/// The ordered set of [`PrimRoute`]s. A plain `Resource` (routes are
/// `Send + Sync` behind `Arc`; the `!Send` stage never lives here). Route
/// order is registration order and is significant — later routes may read
/// components earlier routes inserted (e.g. a material route after the mesh
/// route).
///
/// `Clone` is cheap (an `Arc` bump per route), which lets the exclusive
/// projection systems pull a snapshot out of the world and then take `&mut
/// World` freely.
#[derive(Resource, Clone, Default)]
pub struct SchemaRegistry {
    routes: Vec<Arc<dyn PrimRoute>>,
}

impl SchemaRegistry {
    /// An empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// The registry with all built-in typed + reflect routes registered, in
    /// the canonical order (transform, visibility, mesh, reflect).
    pub fn builtin() -> Self {
        let mut r = Self::new();
        r.register(xform::XformRoute);
        r.register(geom::VisibilityRoute);
        r.register(geom::MeshRoute);
        // Primitive shapes (Cube/Sphere/…) → Bevy primitive meshes.
        r.register(shapes::ShapesRoute);
        // Points → PointList mesh, BasisCurves → LineList mesh.
        r.register(points::PointsRoute);
        r.register(curves::CurvesRoute);
        // Material after mesh/shapes: it replaces the placeholder material.
        r.register(material::MaterialRoute);
        // Skin after mesh: it replaces the rest mesh with deformed geometry.
        r.register(skel::SkinRoute);
        r.register(light::LightRoute);
        r.register(dome::DomeLightRoute);
        r.register(camera::CameraRoute);
        r.register(instancer::PointInstancerRoute);
        // Physics schemas → marker components for an app's physics backend.
        r.register(physics::PhysicsRoute);
        // Media/volume schemas → data markers for an app's audio/volume backend.
        r.register(audio::SpatialAudioRoute);
        r.register(audio::VolumeRoute);
        // Render/procedural/UI schemas → data markers (config, evaluator, notes).
        r.register(coverage::RenderSettingsRoute);
        r.register(coverage::ProceduralRoute);
        r.register(coverage::BackdropRoute);
        // Unloaded payloads → placeholder marker.
        r.register(payload::PayloadRoute);
        r.register(reflect::ReflectRoute);
        r
    }

    /// Append a route. This is the analog of "make a component available in
    /// `bsn!`": apps register routes for their own schemas/components.
    pub fn register<R: PrimRoute>(&mut self, route: R) {
        self.routes.push(Arc::new(route));
    }

    /// Number of registered routes.
    pub fn len(&self) -> usize {
        self.routes.len()
    }

    /// Whether the registry has no routes.
    pub fn is_empty(&self) -> bool {
        self.routes.is_empty()
    }

    /// Run every matching route's [`project`](PrimRoute::project) on `entity`,
    /// resolving animated attributes at the world's [`StageTime`] (if any).
    pub fn project_prim(&self, stage: &Stage, path: &Path, world: &mut World, entity: Entity) {
        let ctx = RouteCtx::at(stage, path, time_of(world));
        for route in &self.routes {
            if route.matches(&ctx) {
                route.project(&ctx, world, entity);
            }
        }
    }

    /// Run every matching route's [`patch`](PrimRoute::patch) on `entity`,
    /// passing the property names that changed on this prim.
    pub fn patch_prim(
        &self,
        stage: &Stage,
        path: &Path,
        world: &mut World,
        entity: Entity,
        changed: &[&str],
    ) {
        let ctx = RouteCtx::at(stage, path, time_of(world));
        for route in &self.routes {
            if route.matches(&ctx) {
                route.patch(&ctx, world, entity, changed);
            }
        }
    }
}

/// The current [`StageTime`] in `world`, if the resource is present.
fn time_of(world: &World) -> Option<f64> {
    world.get_resource::<StageTime>().map(|t| t.current)
}

/// Applies a gprim's `doubleSided` opinion to the material that will shade it.
///
/// Bevy back-face culls by default, so a `doubleSided` surface has to turn the
/// cull mode *off* as well as set the flag — the flag alone only fixes the
/// lighting of a back face that is still being discarded.
///
/// This has to be reapplied by every route that builds a material, not just the
/// one that reads the geometry: `doubleSided` lives on the gprim while the cull
/// mode lives on the material, and
/// [`MaterialRoute`](material::MaterialRoute) *replaces* whatever the geometry
/// route attached. Miss it there and binding a material to a leaf silently
/// re-culls it.
///
/// One-way on purpose. USD's default is `false`, which is also
/// [`StandardMaterial`]'s, so an absent opinion must not stomp a material that
/// asked to be double-sided for some other reason.
pub(crate) fn apply_double_sided(material: &mut StandardMaterial, double_sided: bool) {
    if double_sided {
        material.double_sided = true;
        material.cull_mode = None;
    }
}

#[cfg(test)]
mod double_sided_tests {
    use super::*;
    use crate::live::{LiveStage, PrimEntities, project_stage};
    use bevy::asset::Assets;
    use bevy::mesh::Mesh;
    use bevy::pbr::MeshMaterial3d;
    use bevy::prelude::{Children, World};
    use openusd::sdf::Value;
    use openusd::usd::Stage;

    /// A triangle at `path`, `doubleSided` only when asked for — an absent
    /// attribute is the case that has to keep culling.
    fn tri(stage: &Stage, path: &str, double_sided: bool) {
        stage.define_prim(path).unwrap().set_type_name("Mesh").unwrap();
        let attr = |name: &str, ty: &str, v: Value| {
            stage
                .create_attribute(format!("{path}.{name}").as_str(), ty)
                .unwrap()
                .set(v)
                .unwrap();
        };
        attr(
            "points",
            "point3f[]",
            Value::Vec3fVec(vec![
                [0.0, 0.0, 0.0].into(),
                [1.0, 0.0, 0.0].into(),
                [0.0, 1.0, 0.0].into(),
            ]),
        );
        attr("faceVertexCounts", "int[]", Value::IntVec(vec![3]));
        attr("faceVertexIndices", "int[]", Value::IntVec(vec![0, 1, 2]));
        if double_sided {
            attr("doubleSided", "bool", Value::Bool(true));
        }
    }

    /// Every way a mesh can reach a material, on one stage: straight through
    /// the geometry route, through the material route on top of it, and baked
    /// into an instancer's prototype.
    fn stage() -> Stage {
        let stage = Stage::builder().in_memory("double_sided.usda").unwrap();
        tri(&stage, "/Flat", true);
        tri(&stage, "/Solid", false);

        tri(&stage, "/Painted", true);
        stage
            .create_relationship("/Painted.material:binding")
            .unwrap()
            .add_target(openusd::sdf::path("/Red").unwrap())
            .unwrap();
        stage.define_prim("/Red").unwrap().set_type_name("Material").unwrap();
        stage
            .define_prim("/Red/Surface")
            .unwrap()
            .set_type_name("Shader")
            .unwrap();
        stage
            .create_attribute("/Red/Surface.info:id", "token")
            .unwrap()
            .set(Value::Token("UsdPreviewSurface".into()))
            .unwrap();
        stage
            .create_attribute("/Red/Surface.inputs:diffuseColor", "color3f")
            .unwrap()
            .set(Value::Vec3f([0.8, 0.1, 0.1].into()))
            .unwrap();
        stage
            .create_attribute("/Red.outputs:surface", "token")
            .unwrap()
            .set_connections([openusd::sdf::path("/Red/Surface.outputs:surface").unwrap()])
            .unwrap();

        tri(&stage, "/Leaf", true);
        stage.define_prim("/PI").unwrap().set_type_name("PointInstancer").unwrap();
        stage
            .create_relationship("/PI.prototypes")
            .unwrap()
            .add_target(openusd::sdf::path("/Leaf").unwrap())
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
        stage
    }

    fn projected() -> (World, PrimEntities) {
        let mut world = World::new();
        world.insert_resource(Assets::<Mesh>::default());
        world.insert_resource(Assets::<StandardMaterial>::default());
        world.insert_resource(SchemaRegistry::builtin());
        let live = LiveStage::new(stage());
        let mut map = PrimEntities::default();
        project_stage(&mut world, &live, &mut map);
        (world, map)
    }

    /// Whether the material shading `entity` draws its back faces.
    fn draws_both_sides(world: &World, entity: Entity) -> bool {
        let handle = &world
            .get::<MeshMaterial3d<StandardMaterial>>(entity)
            .expect("a projected gprim carries a material")
            .0;
        let m = world
            .resource::<Assets<StandardMaterial>>()
            .get(handle)
            .expect("its handle resolves");
        m.cull_mode.is_none() && m.double_sided
    }

    /// The bug this fixes: a `doubleSided` surface was read off the stage and
    /// then shaded with Bevy's default material, which back-face culls. A
    /// zero-thickness gprim — a leaf, a card, a sheet of grass — rendered
    /// *nothing at all* from behind, so a scatter of them came out full of
    /// holes that moved with the camera.
    #[test]
    fn a_double_sided_gprim_draws_from_behind() {
        let (world, map) = projected();
        assert!(
            draws_both_sides(&world, map.entity("/Flat").unwrap()),
            "straight through the geometry route"
        );
        assert!(
            draws_both_sides(&world, map.entity("/Painted").unwrap()),
            "and still so once a bound material replaces that placeholder"
        );
    }

    /// An instancer bakes its prototypes rather than projecting them as their
    /// own entities, so they never pass through the geometry route and the
    /// opinion has to be honoured again during the bake. This is the path a
    /// scattered leaf actually takes.
    #[test]
    fn a_baked_prototype_keeps_its_double_sidedness() {
        let (world, map) = projected();
        let instance = world
            .get::<Children>(map.entity("/PI").unwrap())
            .expect("the instancer spawned its instances")
            .iter()
            .next()
            .expect("one instance");
        assert!(
            draws_both_sides(&world, *instance),
            "a prototype baked into an instance is not back-face culled"
        );
    }

    /// The other half of the contract: USD's default is single-sided, and that
    /// has to stay Bevy's default too. Turning culling off for everything would
    /// hide it as thoroughly as leaving it on did.
    #[test]
    fn a_plain_gprim_is_still_culled() {
        let (world, map) = projected();
        assert!(
            !draws_both_sides(&world, map.entity("/Solid").unwrap()),
            "no opinion means USD's default, which is single-sided"
        );
    }

    /// One-way, so that an absent USD opinion cannot stomp a material that was
    /// made double-sided for some other reason.
    #[test]
    fn applying_it_never_turns_culling_back_on() {
        let mut m = StandardMaterial {
            double_sided: true,
            cull_mode: None,
            ..StandardMaterial::default()
        };
        apply_double_sided(&mut m, false);
        assert!(
            m.double_sided && m.cull_mode.is_none(),
            "false leaves it alone"
        );

        let mut m = StandardMaterial::default();
        assert!(m.cull_mode.is_some(), "Bevy culls by default");
        apply_double_sided(&mut m, true);
        assert!(
            m.double_sided && m.cull_mode.is_none(),
            "true turns culling off"
        );
    }
}
