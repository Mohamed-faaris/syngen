# Scene Generator boundary

Scene Generator owns deterministic scene meaning: environment geometry,
placements, assets, materials, camera pose, lighting and randomization.
Its output is `SceneArtifact`, currently wrapping the existing deterministic
`ScenePlan` and asset inventory. This preserves compatibility with existing
renderers while defining the ownership boundary.

`usd_compiler.compile_scene_plan` compiles normalized scene geometry to the
SynGen USD profile. It intentionally fails on texture-bearing primitives rather
than silently dropping texture data. Texture authoring and complete camera
calibration metadata are not yet implemented; this compiler is not feature
complete for every GLTF feature.
