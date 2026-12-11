# 四旋翼参考飞行数据

`drone_racing/` 包含已由固定上游官方 `tools/download_drone_racing.py --set autonomous` 下载、校验并转换的 18 条自主飞行轨迹；使用原版转换结果，无须再次下载约 4.7 GB 的分卷压缩包即可重现本轮 ellipse 任务。数据由 [Race Against the Machine v3.0.0](https://github.com/tii-racing/drone-racing-dataset/releases/tag/v3.0.0) 提供，遵循其 CC BY 4.0 许可，请保留原作者及数据集署名。

`drone_racing/provenance.json` 保留官方发布分卷 SHA-256、下载脚本 SHA-256、18 个转换 NPZ 的 SHA-256。新的仓库相对路径索引见 [artifacts/manifest.json](../artifacts/manifest.json)。原始大压缩包未迁移，18 个转换文件均直接纳入本仓库。

参考数据是飞行目标，不是预训练的 world model。训练中的真实转移来自本仓库 MuJoCo-Warp 四旋翼环境与当前 policy 在线交互，WM 用这些转移拟合，策略再在 WM 上优化。详见 [完整说明](../NOTE_zh.md)。
