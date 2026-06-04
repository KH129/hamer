"""Wrapper that stubs pytorch3d (only used by HaPTIC's visualizer, not inference).

Runs the existing generate_ho3d_pred_haptic.py without needing pytorch3d installed.
"""
import sys, types, runpy, os

# Stub pytorch3d before HAPTIC import chain pulls it in
def _make(name, attrs=None):
    m = types.ModuleType(name)
    for k, v in (attrs or {}).items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m

_make("pytorch3d")
_make("pytorch3d.renderer", {
    "TexturesVertex": type("TexturesVertex", (), {}),
    "MeshRenderer": type("MeshRenderer", (), {}),
    "MeshRasterizer": type("MeshRasterizer", (), {}),
    "RasterizationSettings": type("RasterizationSettings", (), {}),
    "SoftPhongShader": type("SoftPhongShader", (), {}),
    "PointLights": type("PointLights", (), {}),
    "HardFlatShader": type("HardFlatShader", (), {}),
    "BlendParams": type("BlendParams", (), {}),
    "look_at_view_transform": lambda *a, **k: (None, None),
})
_make("pytorch3d.renderer.cameras", {
    "PerspectiveCameras": type("PerspectiveCameras", (), {}),
    "FoVPerspectiveCameras": type("FoVPerspectiveCameras", (), {}),
    "OrthographicCameras": type("OrthographicCameras", (), {}),
    "look_at_view_transform": lambda *a, **k: (None, None),
})
_make("pytorch3d.structures", {"Meshes": type("Meshes", (), {})})
_make("pytorch3d.ops", {"sample_points_from_meshes": lambda *a, **k: None})
_make("pytorch3d.loss", {"chamfer_distance": lambda *a, **k: (None, None)})
_make("pytorch3d.transforms", {
    "matrix_to_axis_angle": lambda *a, **k: None,
    "axis_angle_to_matrix": lambda *a, **k: None,
    "rotation_6d_to_matrix": lambda *a, **k: None,
    "matrix_to_rotation_6d": lambda *a, **k: None,
    "quaternion_to_matrix": lambda *a, **k: None,
})
_make("pytorch3d.io", {"save_obj": lambda *a, **k: None, "load_obj": lambda *a, **k: None})
_make("pytorch3d.vis")
_make("pytorch3d.vis.plotly_vis", {"plot_scene": lambda *a, **k: None})
_make("pytorch3d.utils", {"cameras_from_opencv_projection": lambda *a, **k: None,
                           "ico_sphere": lambda *a, **k: None})

# Heavy hammer: stub nnutils.visualizer entirely with empty callables.
_vis = _make("nnutils.visualizer", {
    "Visualizer": type("Visualizer", (), {"__init__": lambda self, *a, **k: None}),
    "draw_world": lambda *a, **k: None,
    "vis_in_cam": lambda *a, **k: None,
    "vis_in_world": lambda *a, **k: None,
    "vis_quad": lambda *a, **k: None,
})

os.environ.setdefault("HAPTIC_ROOT", "/datadisk/t-zeyihuang/haptic")
sys.path.insert(0, "/datadisk/t-zeyihuang/haptic_tbptt")
sys.path.insert(0, "/datadisk/t-zeyihuang/haptic")

runpy.run_path("/datadisk/t-zeyihuang/haptic_tbptt/bench/generate_ho3d_pred_haptic.py",
               run_name="__main__")
