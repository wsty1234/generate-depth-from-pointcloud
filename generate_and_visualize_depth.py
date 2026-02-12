import numpy as np
import cupy as cp
import open3d as o3d
import os
import time
import math
import argparse
import glob
from numba import njit
from concurrent.futures import ProcessPoolExecutor
import matplotlib.pyplot as plt
from tqdm import tqdm
import multiprocessing

# 相机参数 (双球模型)
# fx, fy, cx, cy, xi, alpha
CAM_PARAMS = (
    372.58563182, 372.98197619,
    869.14332595, 866.3962873,
    -0.2437426, 0.59669132
)

WIDTH = 1728
HEIGHT = 1728
POINT_SIZE = 2

def calculate_boundary_w2(alpha, xi):
    if alpha <= 0.5:
        w1 = alpha / (1 - alpha)
    else:
        w1 = (1 - alpha) / alpha
    
    term = 2 * w1 * xi + xi * xi + 1
    if term < 0: term = 0
    
    w2 = w1 + xi / math.sqrt(term)
    return w2

compute_projections_kernel = cp.RawKernel(r'''
extern "C" __global__
void compute_projections(const float* points, int n, 
                         const float* R, const float* t,
                         float fx, float fy, float cx, float cy,
                         float xi, float alpha, float w2,
                         int width, int height,
                         int* us, int* vs, float* dists, bool* valid) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    
    float r00 = R[0], r01 = R[1], r02 = R[2];
    float r10 = R[3], r11 = R[4], r12 = R[5];
    float r20 = R[6], r21 = R[7], r22 = R[8];
    float t0 = t[0], t1 = t[1], t2 = t[2];
    
    float px = points[i * 3 + 0];
    float py = points[i * 3 + 1];
    float pz = points[i * 3 + 2];
    
    float x = px * r00 + py * r01 + pz * r02 + t0;
    float y = px * r10 + py * r11 + pz * r12 + t1;
    float z = px * r20 + py * r21 + pz * r22 + t2;
    
    float d_sq = x * x + y * y + z * z;
    float d1 = sqrtf(d_sq);
    
    if (d1 < 0.1f) {
        valid[i] = false;
        return;
    }
    
    if (z <= -w2 * d1) {
        valid[i] = false;
        return;
    }
    
    float zxi = xi * d1 + z;
    float d2 = sqrtf(x * x + y * y + zxi * zxi);
    float div = alpha * d2 + (1.0f - alpha) * zxi;
    
    if (div == 0.0f) {
        valid[i] = false;
        return;
    }
    
    float inv_div = 1.0f / div;
    float u_val = fx * x * inv_div + cx;
    float v_val = fy * y * inv_div + cy;
    
    int u = int(roundf(u_val));
    int v = int(roundf(v_val));
    
    if (u >= 0 && u < width && v >= 0 && v < height) {
        us[i] = u;
        vs[i] = v;
        dists[i] = d1;
        valid[i] = true;
    } else {
        valid[i] = false;
    }
}
''', 'compute_projections')

render_depth_batch_kernel = cp.RawKernel(r'''
extern "C" __device__
float atomicMin_f(float* address, float val) {
    int* address_as_i = (int*)address;
    int old = *address_as_i, assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) <= val) break;
        old = atomicCAS(address_as_i, assumed, __float_as_int(val));
    } while (assumed != old);
    return __int_as_float(old);
}

extern "C" __global__
void render_depth_batch(const int* __restrict__ batch_us, const int* __restrict__ batch_vs, 
                       const float* __restrict__ batch_dists, const bool* __restrict__ batch_valid,
                       int batch_size, int n, int width, int height, int psize, 
                       float* __restrict__ batch_depth_maps) {
    int b = blockIdx.x;
    int i = threadIdx.x + blockIdx.y * blockDim.x;
    
    if (i >= n) return;
    
    int offset = b * n;
    int idx = offset + i;
    
    if (!batch_valid[idx]) return;
    
    int u = batch_us[idx];
    int v = batch_vs[idx];
    float d = batch_dists[idx];
    
    int point_offset = psize / 2;
    
    float* depth_map = batch_depth_maps + b * width * height;
    
    for (int dy = -point_offset; dy <= point_offset; dy++) {
        int vv = v + dy;
        if (vv < 0 || vv >= height) continue;
        for (int dx = -point_offset; dx <= point_offset; dx++) {
            int uu = u + dx;
            if (uu < 0 || uu >= width) continue;
            
            int map_idx = vv * width + uu;
            atomicMin_f(&depth_map[map_idx], d);
        }
    }
}
''', 'render_depth_batch')

@njit(fastmath=True)
def render_depth_painter(u, v, d, width, height, psize, depth_map):
    offset = psize // 2
    n = len(u)
    
    for i in range(n):
        uc, vc, dist = u[i], v[i], d[i]
        
        if psize == 1:
             depth_map[vc, uc] = dist
        else:
            for dy in range(-offset, offset+1):
                vv = vc + dy
                if vv < 0 or vv >= height: continue
                for dx in range(-offset, offset+1):
                    uu = uc + dx
                    if 0 <= uu < width:
                        depth_map[vv, uu] = dist

def compute_projections_batch_gpu(points_gpu, batch_R_gpu, batch_t_gpu, fx, fy, cx, cy, xi, alpha, w2, width, height, batch_size):
    n = points_gpu.shape[0]
    
    us_gpu_batch = cp.empty((batch_size, n), dtype=cp.int32)
    vs_gpu_batch = cp.empty((batch_size, n), dtype=cp.int32)
    dists_gpu_batch = cp.empty((batch_size, n), dtype=cp.float32)
    valid_gpu_batch = cp.zeros((batch_size, n), dtype=cp.bool_)
    
    threads_per_block = 256
    blocks_per_grid = (n + threads_per_block - 1) // threads_per_block
    
    streams = [cp.cuda.Stream() for _ in range(batch_size)]
    
    for b in range(batch_size):
        with streams[b]:
            compute_projections_kernel(
                (blocks_per_grid,), (threads_per_block,),
                (points_gpu, n, batch_R_gpu[b], batch_t_gpu[b],
                 np.float32(fx), np.float32(fy), np.float32(cx), np.float32(cy),
                 np.float32(xi), np.float32(alpha), np.float32(w2),
                 width, height,
                 us_gpu_batch[b], vs_gpu_batch[b], dists_gpu_batch[b], valid_gpu_batch[b])
            )
    
    for stream in streams:
        stream.synchronize()
    
    return us_gpu_batch, vs_gpu_batch, dists_gpu_batch, valid_gpu_batch

def render_depth_map_gpu(us_gpu, vs_gpu, dists_gpu, valid_gpu, width, height, psize):
    return render_depth_batch_gpu(
        cp.expand_dims(us_gpu, 0), 
        cp.expand_dims(vs_gpu, 0), 
        cp.expand_dims(dists_gpu, 0), 
        cp.expand_dims(valid_gpu, 0), 
        1, width, height, psize
    )[0]

def render_depth_batch_gpu(us_batch_gpu, vs_batch_gpu, dists_batch_gpu, valid_batch_gpu, 
                           batch_size, width, height, psize):
    n = us_batch_gpu.shape[1]
    
    depth_gpu_batch = cp.full((batch_size, height, width), cp.inf, dtype=cp.float32)
    
    threads_per_block = 256
    blocks_per_grid_y = (n + threads_per_block - 1) // threads_per_block
    
    if n > 0 and batch_size > 0:
        render_depth_batch_kernel(
            (batch_size, blocks_per_grid_y), (threads_per_block, 1),
            (us_batch_gpu, vs_batch_gpu, dists_batch_gpu, valid_batch_gpu, 
             batch_size, n, width, height, psize, depth_gpu_batch)
        )
    
    depth_cpu_batch = depth_gpu_batch.get()
    depth_cpu_batch[depth_cpu_batch == cp.inf] = 0
    
    return depth_cpu_batch

def compute_projections_gpu(points_gpu, R_gpu, t_gpu, fx, fy, cx, cy, xi, alpha, w2, width, height):
    n = points_gpu.shape[0]
    
    us_gpu = cp.empty(n, dtype=cp.int32)
    vs_gpu = cp.empty(n, dtype=cp.int32)
    dists_gpu = cp.empty(n, dtype=cp.float32)
    valid_gpu = cp.zeros(n, dtype=cp.bool_)
    
    threads_per_block = 256
    blocks_per_grid = (n + threads_per_block - 1) // threads_per_block
    
    compute_projections_kernel(
        (blocks_per_grid,), (threads_per_block,),
        (points_gpu, n, R_gpu, t_gpu,
         np.float32(fx), np.float32(fy), np.float32(cx), np.float32(cy),
         np.float32(xi), np.float32(alpha), np.float32(w2),
         width, height,
         us_gpu, vs_gpu, dists_gpu, valid_gpu)
    )
    
    return us_gpu, vs_gpu, dists_gpu, valid_gpu

def process_and_save_depth(depth_map, output_path, max_dist=50.0):
    """
    处理深度图并保存翻转后的PNG图像
    """
    depth = depth_map.copy()
    
    valid_mask = depth > 0.1
    depth[~valid_mask] = 50.0
    
    if not np.any(valid_mask):
        return False
    
    depth_vis = np.clip(depth, 0, max_dist)
    
    depth_img = (1 / (depth_vis + 10) - 1 / 60.0) / 0.07812 * 255
    depth_img = depth_img.astype(np.uint8)
    
    flipped_image = np.flipud(depth_img)
    
    plt.imsave(output_path, flipped_image, cmap='gray')
    return True

def process_batch_task(task_info):
    """
    处理一批深度图并保存为PNG
    """
    depth_maps_batch, output_paths, max_dist = task_info
    
    for i, (depth_map, output_path) in enumerate(zip(depth_maps_batch, output_paths)):
        if output_path is not None:
            process_and_save_depth(depth_map, output_path, max_dist)
    
    return len(depth_maps_batch)

def main():
    parser = argparse.ArgumentParser(description='Generate and visualize depth maps using GPU acceleration')
    parser.add_argument('--input_dir', type=str, required=True, help='Input directory containing PCD and TXT (pose) files')
    parser.add_argument('--batch_size', type=int, default=4, help='Number of poses to process in parallel (default: 4)')
    parser.add_argument('--max_dist', type=float, default=50.0, help='Max visualization distance (default: 50.0)')
    args = parser.parse_args()

    if not os.path.exists(args.input_dir):
        print(f"错误: 输入目录不存在: {args.input_dir}")
        return

    pcd_files = glob.glob(os.path.join(args.input_dir, '*.pcd'))
    if len(pcd_files) == 0:
        print(f"错误: 在目录中未找到 .pcd 文件: {args.input_dir}")
        return
    if len(pcd_files) > 1:
        print(f"警告: 找到多个 .pcd 文件，将使用第一个: {pcd_files[0]}")
    pcd_file = pcd_files[0]

    txt_files = glob.glob(os.path.join(args.input_dir, '*.txt'))
    if len(txt_files) == 0:
        print(f"错误: 在目录中未找到 .txt (pose) 文件: {args.input_dir}")
        return
    if len(txt_files) > 1:
        print(f"警告: 找到多个 .txt 文件，将使用第一个: {txt_files[0]}")
    pose_file = txt_files[0]

    output_dir = os.path.join(os.path.dirname(pcd_file), 'depth')
    os.makedirs(output_dir, exist_ok=True)

    print(f"正在读取点云: {pcd_file} ...")
    if not os.path.exists(pcd_file):
        print("错误: 文件不存在")
        return

    pcd = o3d.io.read_point_cloud(pcd_file)
    points = np.asarray(pcd.points, dtype=np.float32)
    points = np.ascontiguousarray(points)
    print(f"点云加载完成: {points.shape[0]} 个点")

    points_gpu = cp.asarray(points)

    print(f"正在读取 Pose: {pose_file} ...")
    poses = []
    with open(pose_file, 'r') as f:
        lines = f.readlines()
    curr = []
    for line in lines:
        parts = line.split()
        if not parts: continue
        curr.append([float(x) for x in parts])
        if len(curr) == 4:
            poses.append(np.array(curr))
            curr = []
    print(f"Pose 加载完成: {len(poses)} 帧")

    fx, fy, cx, cy, xi, alpha = CAM_PARAMS
    w2 = calculate_boundary_w2(alpha, xi)
    print(f"双球模型参数: alpha={alpha}, xi={xi}")
    print(f"计算得到视场截断平面参数 w2={w2:.5f}")

    print("正在预热 GPU 内核...")
    dummy_points = points_gpu[:100]
    dummy_R = cp.eye(3, dtype=cp.float32).ravel()
    dummy_t = cp.zeros(3, dtype=cp.float32)
    
    _ = compute_projections_gpu(dummy_points, dummy_R, dummy_t,
                                fx, fy, cx, cy, xi, alpha, w2, WIDTH, HEIGHT)
    
    print("正在编译 Numba 内核...")
    dummy_map = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    render_depth_painter(np.zeros(1,dtype=np.int32), np.zeros(1,dtype=np.int32),
                         np.zeros(1,dtype=np.float32), WIDTH, HEIGHT, POINT_SIZE, dummy_map)
    
    print("正在预热 GPU渲染kernel...")
    dummy_us = cp.zeros(100, dtype=cp.int32)
    dummy_vs = cp.zeros(100, dtype=cp.int32)
    dummy_dists = cp.ones(100, dtype=cp.float32)
    dummy_valid = cp.ones(100, dtype=bool)
    _ = render_depth_map_gpu(dummy_us, dummy_vs, dummy_dists, dummy_valid, WIDTH, HEIGHT, POINT_SIZE)
    
    cp.cuda.Device().synchronize()
    print("预热完成，开始处理。")

    batch_size = args.batch_size
    max_dist = args.max_dist
    print(f"使用批处理模式，batch_size={batch_size}")
    print(f"最大可视化距离: {max_dist}米")
    t_total_start = time.time()
    
    num_poses = len(poses)
    gpu_times = []
    render_times = []
    process_times = []
    
    num_workers = multiprocessing.cpu_count()
    
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        for batch_start in range(0, num_poses, batch_size):
            batch_end = min(batch_start + batch_size, num_poses)
            current_batch_size = batch_end - batch_start
            t_batch_start = time.time()
            
            t_pose_prep = time.time()
            batch_R_list = []
            batch_t_list = []
            for i in range(batch_start, batch_end):
                pose_tcw = np.linalg.inv(poses[i])
                R = np.ascontiguousarray(pose_tcw[:3, :3].astype(np.float32))
                t = np.ascontiguousarray(pose_tcw[:3, 3].astype(np.float32))
                batch_R_list.append(R)
                batch_t_list.append(t)
            pose_prep_time = time.time() - t_pose_prep
            
            t_gpu_start = time.time()
            batch_R_gpu = [cp.asarray(R).ravel() for R in batch_R_list]
            batch_t_gpu = [cp.asarray(t) for t in batch_t_list]
            
            us_batch_gpu, vs_batch_gpu, dists_batch_gpu, valid_batch_gpu = compute_projections_batch_gpu(
                points_gpu, batch_R_gpu, batch_t_gpu, 
                fx, fy, cx, cy, xi, alpha, w2, WIDTH, HEIGHT, current_batch_size
            )
            gpu_time = time.time() - t_gpu_start
            
            t_render_start = time.time()
            depth_maps_batch = render_depth_batch_gpu(
                us_batch_gpu, 
                vs_batch_gpu, 
                dists_batch_gpu, 
                valid_batch_gpu,
                current_batch_size, 
                WIDTH, HEIGHT, POINT_SIZE
            )
            render_time = time.time() - t_render_start
            
            t_process_start = time.time()
            output_paths = []
            for b in range(current_batch_size):
                i = batch_start + b
                png_name = f"{i:04d}.png"
                out_path = os.path.join(output_dir, png_name)
                output_paths.append(out_path)
            
            executor.submit(process_batch_task, (depth_maps_batch, output_paths, max_dist))
            process_time = time.time() - t_process_start
            
            gpu_times.append(gpu_time)
            render_times.append(render_time)
            process_times.append(process_time)
            
            total_valid = sum(cp.sum(valid_batch_gpu[b]).get() for b in range(current_batch_size))
            avg_valid = total_valid // current_batch_size
            
            batch_time = time.time() - t_batch_start
            print(f"\rFrame {batch_end}/{num_poses} | GPU: {gpu_time:.3f}s | Render: {render_time:.3f}s | Process: {process_time:.3f}s | Total: {batch_time:.3f}s | Valid: ~{avg_valid}  ", end="", flush=True)

    print(f"\n\n全部完成! 总耗时: {time.time() - t_total_start:.2f} 秒")
    print(f"\n性能统计:")
    print(f"  平均GPU投影时间: {np.mean(gpu_times):.3f}s (batch_size={batch_size})")
    print(f"  平均GPU渲染时间: {np.mean(render_times):.3f}s")
    print(f"  平均处理保存时间: {np.mean(process_times):.3f}s (并行保存)")
    print(f"翻转后深度图保存在: {os.path.abspath(output_dir)}")

if __name__ == '__main__':
    main()
