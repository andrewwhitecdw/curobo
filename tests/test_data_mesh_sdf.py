'''Regression test for MeshData.compute_local_sdf max_dist handling.'''

import unittest

import numpy as np
import warp as wp

from curobo._src.geom.data.data_mesh import MeshDataWarp, compute_local_sdf


@wp.kernel
def _sdf_kernel(obs_set: MeshDataWarp, query_pt: wp.vec3, out_dist: wp.array(dtype=wp.float32)):
    tid = wp.tid()
    out_dist[tid] = compute_local_sdf(obs_set, 0, 0, query_pt)


class ComputeLocalSdfTest(unittest.TestCase):
    def test_small_mesh_outside_within_max_dist(self):
        device = wp.get_device('cpu')

        # tiny cube of side 0.01 centered at origin
        verts = np.array(
            [
                [-0.005, -0.005, -0.005],
                [ 0.005, -0.005, -0.005],
                [ 0.005,  0.005, -0.005],
                [-0.005,  0.005, -0.005],
                [-0.005, -0.005,  0.005],
                [ 0.005, -0.005,  0.005],
                [ 0.005,  0.005,  0.005],
                [-0.005,  0.005,  0.005],
            ],
            dtype=np.float32,
        )
        faces = np.array(
            [
                [4, 5, 6],
                [4, 6, 7],
                [0, 2, 1],
                [0, 3, 2],
                [1, 6, 5],
                [1, 2, 6],
                [0, 4, 7],
                [0, 7, 3],
                [0, 5, 4],
                [0, 1, 5],
                [2, 7, 6],
                [2, 3, 7],
            ],
            dtype=np.int32,
        )

        v = wp.array(verts, dtype=wp.vec3, device=device)
        f = wp.array(faces.ravel(), dtype=int, device=device)
        mesh = wp.Mesh(points=v, indices=f)

        obs_set = MeshDataWarp()
        obs_set.mesh_ids = wp.array([mesh.id], dtype=wp.uint64, device=device)
        obs_set.dims = wp.array([[0.01, 0.01, 0.01, 0.0]], dtype=wp.float32, device=device)
        obs_set.inv_pose = wp.array(
            [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]],
            dtype=wp.float32,
            device=device,
        )
        obs_set.enable = wp.array([1], dtype=wp.uint8, device=device)
        obs_set.n_per_env = wp.array([1], dtype=wp.int32, device=device)
        obs_set.max_n = 1
        obs_set.num_envs = 1
        obs_set.max_dist = 0.1

        out = wp.zeros(1, dtype=wp.float32, device=device)
        query = wp.vec3(0.0, 0.0, 0.05)
        wp.launch(_sdf_kernel, dim=1, inputs=[obs_set, query, out], device=device)

        dist = wp.to_torch(out)[0].item()
        # True distance from (0,0,0.05) to the cube at z in [-0.005, 0.005] is 0.045
        self.assertGreater(dist, 0.04)


if __name__ == '__main__':
