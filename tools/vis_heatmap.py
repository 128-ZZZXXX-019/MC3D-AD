import os
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt


# ========= 配置区 =========
VIS_ROOT = "D:/Multi-category/MC3D-AD-main/vis_compound"          # 你的 txt 根目录
OUT_ROOT = "D:/Multi-category/MC3D-AD-main/vis_compound_png"      # 输出 png 根目录
POINT_SIZE = 2.0
WINDOW_SIZE = 800
COLORMAP = plt.cm.jet              # jet / plasma / turbo 都可以
# =========================


def load_heatmap_txt(txt_path):
    """
    txt: x y z score
    """
    data = np.loadtxt(txt_path)
    points = data[:, :3]
    scores = data[:, 3]
    scores = np.clip(scores, 0.0, 1.0)
    return points, scores


def render_and_save(points, scores, save_path):
    # score -> RGB
    colors = COLORMAP(scores)[:, :3]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    vis = o3d.visualization.Visualizer()
    vis.create_window(
        visible=False,
        width=WINDOW_SIZE,
        height=WINDOW_SIZE
    )
    vis.add_geometry(pcd)

    # 渲染参数（论文风格）
    opt = vis.get_render_option()
    opt.background_color = np.array([1.0, 1.0, 1.0])
    opt.point_size = POINT_SIZE
    opt.light_on = False

    ctr = vis.get_view_control()
    ctr.set_front([0, 0, -1])
    ctr.set_lookat(pcd.get_center())
    ctr.set_up([0, -1, 0])
    ctr.set_zoom(0.7)

    vis.poll_events()
    vis.update_renderer()
    vis.capture_screen_image(save_path)

    vis.destroy_window()


def main():
    for clsname in os.listdir(VIS_ROOT):
        cls_dir = os.path.join(VIS_ROOT, clsname)
        if not os.path.isdir(cls_dir):
            continue

        out_cls_dir = os.path.join(OUT_ROOT, clsname)
        os.makedirs(out_cls_dir, exist_ok=True)

        for fname in os.listdir(cls_dir):
            if not fname.endswith("_heatmap.txt"):
                continue

            txt_path = os.path.join(cls_dir, fname)
            base = fname.replace("_heatmap.txt", "")
            save_path = os.path.join(out_cls_dir, base + ".png")

            print(f"[INFO] Rendering {txt_path}")
            points, scores = load_heatmap_txt(txt_path)
            render_and_save(points, scores, save_path)

    print("All heatmaps rendered.")


if __name__ == "__main__":
    main()
