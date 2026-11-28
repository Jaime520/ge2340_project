# GE2340 Group 44 · Phase 2 实验程序

主程序是 rerun_front_back.py。它依次运行颜色和边缘、CLIP 图片、CLIP 图片加文字三种方法，并对每种方法应用 pilot_thresholds.json 里的门槛。

## 准备数据
把本包解压到一个文件夹。把以下四项从原项目复制到同一个文件夹，保留文件名和相对位置。

    rerun_front_back.py
    compare_clip.py
    run_baseline.py
    pilot_thresholds.json
    Catalogue_With_Front_And_Back.xlsx
    records.xlsx
    catalogue/   （14 张登记照片）
    queries/     （16 张查询照片）

Catalogue_With_Front_And_Back.xlsx 提供修正后的登记物品和照片配对。records.xlsx 的 Queries 表提供查询描述和库外标记。两份都需要。

## 运行（Windows PowerShell）
在解压后的文件夹打开终端。原实验使用 64 位 Python 3.12 和 CPU。首次安装依赖、首次下载模型需要联网。

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe rerun_front_back.py . combined_rerun.csv

以后使用同一环境、同一数据时，只需要最后一条命令。也可以把最后一条命令中的点改为带引号的数据文件夹完整路径。

## 核对结果
用 Excel 打开 combined_rerun.csv。预期有 48 行实验记录（16 张照片 × 3 种方法），另外有 1 行表头。expected 是正确答案，expected_rank 是正确物品在所有候选中的名次，decision 是应用门槛后的最终判断。NONE 表示没找到。预测阶段只使用查询照片和可选文字。

本次记录中，三种方法都对 Q15 和 Q16 返回 NONE。按颜色和边缘、CLIP 图片、CLIP 图片加文字的顺序，14 件库内物品的最终首选命中数依次为 6、8、8。门槛使用这批查询选定，因此这些是初步评估结果。
