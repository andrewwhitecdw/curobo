import pytest
import torch
import numpy as np
from types import SimpleNamespace

warp = pytest.importorskip('warp')
import warp as wp

from curobo._src.geom.data.data_mesh import MeshData, MeshDataWarp, compute_local_sdf_with_grad
from curobo._src.types.device_cfg import DeviceCfg
import curobo._src.geom.data.data_mesh as mesh_mod


@pytest.fixture
def device_cfg():
    return DeviceCfg(device='cpu', dtype=torch.float32)


@pytest.fixture(autouse=True)
def fake_pose_and_mesh(monkeypatch, device_cfg):
    def fake_load(mesh):
        lower = torch.zeros(3, device=device_cfg.device, dtype=device_cfg.dtype)
        upper = torch.ones(3, device=device_cfg.device, dtype=device_cfg.dtype)
        mid = abs(hash(mesh.name)) % (2 ** 63)

        class FakeCache:
            name = mesh.name
            mesh_id = mid

            def get_bounds(self):
                return lower.clone(), upper.clone()

        return FakeCache()

    monkeypatch.setattr(MeshData, '_load_mesh_into_cache', fake_load)

    class FakePose:
        def __init__(self, vec):
            if isinstance(vec, list):
                vec = torch.tensor(vec, device=device_cfg.device, dtype=device_cfg.dtype)
            self._vec = vec

        def inverse(self):
            return FakePose(self._vec)

        def get_pose_vector(self):
            return self._vec

    class FakePoseCls:
        @staticmethod
        def from_list(pose, device_cfg):
            return FakePose(pose)

        @staticmethod
        def from_batch_list(poses, device_cfg):
            if len(poses) == 0:
                return FakePose(torch.empty(0, 7, device=device_cfg.device, dtype=device_cfg.dtype))
            mat = torch.stack([torch.as_tensor(p, device=device_cfg.device, dtype=device_cfg.dtype) for p in poses])
            return FakePose(mat)

    monkeypatch.setattr('curobo._src.geom.data.data_mesh.Pose', FakePoseCls)


def _mesh(name, pose=None):
    return SimpleNamespace(name=name, pose=pose or [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])


def test_load_batch_populates_env(device_cfg):
    md = MeshData.create_cache(max_n=4, num_envs=1, device_cfg=device_cfg)
    meshes = [_mesh('a'), _mesh('b')]
    md.load_batch(meshes, env_idx=0)
    assert md.get_active_count(0) == 2
    assert md.get_names(0) == ['a', 'b']
    assert md.enable[0, :2].tolist() == [1, 1]
    assert md.enable[0, 2:].sum().item() == 0
    assert (md.mesh_ids[0, :2] != 0).all()
    assert md.count[0].item() == 2


def test_load_batch_empty_clears_existing(device_cfg):
    md = MeshData.create_cache(max_n=4, num_envs=1, device_cfg=device_cfg)
    md.load_batch([_mesh('a'), _mesh('b')], env_idx=0)
    md.load_batch([], env_idx=0)
    assert md.get_active_count(0) == 0
    assert md.enable[0].sum().item() == 0
    assert md.names[0] == [None] * 4


def test_load_batch_exceeds_max_n_raises(device_cfg):
    md = MeshData.create_cache(max_n=2, num_envs=1, device_cfg=device_cfg)
    with pytest.raises(RuntimeError):
        md.load_batch([_mesh('a'), _mesh('b'), _mesh('c')], env_idx=0)


def test_add_increments_count_and_returns_index(device_cfg):
    md = MeshData.create_cache(max_n=3, num_envs=1, device_cfg=device_cfg)
    idx = md.add(_mesh('m1'))
    assert idx == 0
    assert md.get_active_count(0) == 1
    assert md.has_name('m1')
    assert md.get_idx('m1') == 0
    idx2 = md.add(_mesh('m2'))
    assert idx2 == 1


def test_add_when_full_raises(device_cfg):
    md = MeshData.create_cache(max_n=1, num_envs=1, device_cfg=device_cfg)
    md.add(_mesh('m1'))
    with pytest.raises(RuntimeError):
        md.add(_mesh('m2'))


def test_update_pose_missing_name_raises(device_cfg):
    md = MeshData.create_cache(max_n=2, num_envs=1, device_cfg=device_cfg)
    with pytest.raises(RuntimeError):
        md.update_pose('missing', w_obj_pose=mesh_mod.Pose.from_list([0.0] * 7, device_cfg))


def test_update_pose_changes_inv_pose(device_cfg):
    md = MeshData.create_cache(max_n=2, num_envs=1, device_cfg=device_cfg)
    md.add(_mesh('m1'))
    orig = md.inv_pose[0, 0, :7].clone()
    md.update_pose('m1', w_obj_pose=mesh_mod.Pose.from_list([1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0], device_cfg))
    new = md.inv_pose[0, 0, :7]
    assert not torch.equal(orig, new)


def test_update_from_warp_id_adds_new_mesh(device_cfg):
    md = MeshData.create_cache(max_n=2, num_envs=1, device_cfg=device_cfg)
    pose = mesh_mod.Pose.from_list([0.0] * 7, device_cfg)
    md.update_from_warp_id(123, 'dynamic', w_obj_pose=pose)
    assert md.has_name('dynamic')
    assert md.get_idx('dynamic') == 0
    assert md.mesh_ids[0, 0].item() == 123
    assert md.get_active_count(0) == 1


def test_update_from_warp_id_updates_existing(device_cfg):
    md = MeshData.create_cache(max_n=2, num_envs=1, device_cfg=device_cfg)
    pose = mesh_mod.Pose.from_list([0.0] * 7, device_cfg)
    md.update_from_warp_id(1, 'dynamic', w_obj_pose=pose)
    md.update_from_warp_id(2, 'dynamic', w_obj_pose=pose)
    assert md.get_active_count(0) == 1
    assert md.mesh_ids[0, 0].item() == 2


def test_update_from_warp_id_full_raises(device_cfg):
    md = MeshData.create_cache(max_n=1, num_envs=1, device_cfg=device_cfg)
    pose = mesh_mod.Pose.from_list([0.0] * 7, device_cfg)
    md.update_from_warp_id(1, 'a', w_obj_pose=pose)
    with pytest.raises(RuntimeError):
        md.update_from_warp_id(2, 'b', w_obj_pose=pose)


def test_has_name_and_get_idx(device_cfg):
    md = MeshData.create_cache(max_n=2, num_envs=1, device_cfg=device_cfg)
    assert not md.has_name('m')
    md.add(_mesh('m'))
    assert md.has_name('m')
    assert md.get_idx('m') == 0
    with pytest.raises(RuntimeError):
        md.get_idx('notfound')


def test_set_enabled(device_cfg):
    md = MeshData.create_cache(max_n=2, num_envs=1, device_cfg=device_cfg)
    md.add(_mesh('m'))
    md.set_enabled('m', False)
    assert md.enable[0, 0].item() == 0
    md.set_enabled('m', True)
    assert md.enable[0, 0].item() == 1
    with pytest.raises(RuntimeError):
        md.set_enabled('missing', False)


def test_clear_single_env_preserves_other(device_cfg):
    md = MeshData.create_cache(max_n=2, num_envs=2, device_cfg=device_cfg)
    md.add(_mesh('a'), env_idx=0)
    md.add(_mesh('b'), env_idx=1)
    md.clear(env_idx=0)
    assert md.get_active_count(0) == 0
    assert md.get_active_count(1) == 1
    assert md.has_name('b', env_idx=1)


def test_clear_all_envs_and_warp_cache(device_cfg):
    md = MeshData.create_cache(max_n=2, num_envs=2, device_cfg=device_cfg)
    md.add(_mesh('a'), env_idx=0)
    md.add(_mesh('b'), env_idx=1)
    md.clear(clear_warp_cache=True)
    assert md.get_active_count(0) == 0
    assert md.get_active_count(1) == 0
    assert md.get_cached_mesh_names() == []


def test_to_warp_struct_fields_and_max_dist_override(device_cfg):
    md = MeshData.create_cache(max_n=3, num_envs=2, device_cfg=device_cfg)
    md.load_batch([_mesh('x'), _mesh('y')], env_idx=0)
    s = md.to_warp(max_dist=0.25)
    assert s.num_envs == 2
    assert s.max_n == 3
    assert s.max_dist == pytest.approx(0.25)
    assert s.mesh_ids.shape[0] == 6
    assert s.dims.shape[0] == 6
    assert s.inv_pose.shape[0] == 6
    assert s.enable.shape[0] == 6
    assert s.n_per_env.shape[0] == 2


def test_is_obs_enabled_respects_n_per_env_boundary(device_cfg):
    md = MeshData.create_cache(max_n=2, num_envs=1, device_cfg=device_cfg)
    md.enable[:] = 1
    s = md.to_warp()
    assert not mesh_mod.is_obs_enabled(s, 0, 0)
    assert not mesh_mod.is_obs_enabled(s, 0, 1)


@pytest.fixture
def cube_mesh(device_cfg):
    verts = np.array([
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
    ], dtype=np.float32)
    faces = np.array([
        [0, 1, 2], [0, 2, 3],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [2, 3, 7], [2, 7, 6],
        [0, 3, 7], [0, 7, 4],
        [1, 2, 6], [1, 6, 5],
    ], dtype=np.int32)
    wp_device = wp.device_from_torch(device_cfg.device)
    v = wp.array(verts, dtype=wp.vec3, device=wp_device)
    f = wp.array(faces.ravel(), dtype=int, device=wp_device)
    return wp.Mesh(points=v, indices=f)


def test_sdf_far_returns_max_distance(cube_mesh, device_cfg):
    md = MeshData.create_cache(max_n=1, num_envs=1, device_cfg=device_cfg)
    wp_device = wp.device_from_torch(device_cfg.device)
    md.mesh_ids[0, 0] = cube_mesh.id
    md.dims[0, 0, :3] = torch.tensor([2.0, 2.0, 2.0], device=device_cfg.device, dtype=device_cfg.dtype)
    md.inv_pose[0, 0, :7] = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], device=device_cfg.device, dtype=device_cfg.dtype)
    md.enable[0, 0] = 1
    md.count[0] = 1
    obs = md.to_warp()
    out = wp.zeros(1, dtype=wp.vec4, device=wp_device)

    @wp.kernel
    def k(obs: MeshDataWarp, out: wp.array(dtype=wp.vec4)):
        out[0] = compute_local_sdf_with_grad(obs, 0, 0, wp.vec3(3.0, 0.0, 0.0), 0.1)

    wp.launch(k, dim=1, inputs=[obs, out], device=wp_device)
    result = wp.to_torch(out)[0]
    max_dist = ((2.0 ** 2) * 3) ** 0.5 * 0.5
    assert result[0].item() == pytest.approx(max_dist, rel=1e-3)
    assert result[1:].abs().sum().item() == pytest.approx(0.0, abs=1e-3)


def test_sdf_with_grad_query_distance_override(cube_mesh, device_cfg):
    md = MeshData.create_cache(max_n=1, num_envs=1, device_cfg=device_cfg)
    wp_device = wp.device_from_torch(device_cfg.device)
    md.mesh_ids[0, 0] = cube_mesh.id
    md.dims[0, 0, :3] = torch.tensor([2.0, 2.0, 2.0], device=device_cfg.device, dtype=device_cfg.dtype)
    md.inv_pose[0, 0, :7] = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], device=device_cfg.device, dtype=device_cfg.dtype)
    md.enable[0, 0] = 1
    md.count[0] = 1
    obs = md.to_warp()
    out = wp.zeros(1, dtype=wp.vec4, device=wp_device)

    @wp.kernel
    def k(obs: MeshDataWarp, out: wp.array(dtype=wp.vec4)):
        out[0] = compute_local_sdf_with_grad(obs, 0, 0, wp.vec3(0.1, 0.0, 0.0), 5.0)

    wp.launch(k, dim=1, inputs=[obs, out], device=wp_device)
    result = wp.to_torch(out)[0]
    assert result[0].item() == pytest.approx(-0.9, rel=1e-2)
    assert result[1].item() == pytest.approx(-1.0, abs=1e-2)
    assert result[2].item() == pytest.approx(0.0, abs=1e-2)
    assert result[3].item() == pytest.approx(0.0, abs=1e-2)
