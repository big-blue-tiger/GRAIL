# Isaac 单手合盖工作日志

更新于 2026-12-03 21:58（北京时间）。GPU 补样复筛后各 100 条。步态优化选集替换 8 条已验收参考，已回传并用训练加载器复核。[训练清单](../data/laptop_grasp_data/walk_close/20261203_3b19fc2_v20_gait_refined/selected.json)

## 任务与接口

起点按面积均匀取自桌前 1–2 m、±75° 扇形，朝向操作站位并加 ±6° 扰动。桌高 0.70–0.80 m，笔记本 XY 各扰动 ±5 cm，初始开角 60–90°。目标 0°。验收要求右手先对握，实测 ≤10° 并保持 0.5 s，底座在桌且机器人站稳。三款各留出 100 场，各须至少 80 场成功。

162 个原资产文件 SHA-256 相符。三款用自由底座和被动铰链，底座/上壳 2.4/0.24 kg，桌面静/动摩擦 1.15/0.95。修正 00006 根偏移后，三款铰链摩擦力矩为 0.328/0.294/0.294 N·m。0°/60°/90° 九组标定通过。训练和推理只在 reset 写入铰链角。

学生输入为五帧 161 维本体/动作历史和 29 维场景状态，含骨盆及右手系桌边、底座位姿、铰链轴、角度/角速度和抓点。学生输出 64 维量化前 latent 和双手二值指令，身体经冻结 FSQ、`g1_dyn` 解码。teacher 仅供 BC 监督，训练由学生驱动。初始输入在 CPU 独立复算，66 维输出和 43 维关节命令最大误差 1.2e-7/3.6e-7。[任务规格](laptop_grasp.md)

## 示范与筛查

按两段真人视频做两阶段操作。拇指与食中指分居盖面两侧，首握下压留缝。整手退出、空载翻到掌心朝上，再由食中指压合。Kimodo 用连续指姿，v12 初握约 0.714。v1–v7 依次排查夹点偏差、反常腕角、提前碰盖、走停接续及近节卡盖。v8 抽手后仅中指加载，v9 双指参与但末段自行落盖，v10 补偿指节挠曲，v11 放缓翻腕，v12 内移夹点并修正腕朝向。v12 桌前四条台架通过，代表样本 1.88 s 对握，4.64 s 在 20.30° 脱离，7.60 s 双指回压，8.32 s 达 0.87°。

| 版本 | 同场景实测与取舍 |
|---|---|
| v12 | 种子 10000–10023 共 72 条，00006/00014/00015 合格 22/18/21 条。10001、10009 三款均在停前碰盖。00006/10001 在 1.515 s 首触，峰力 1159 N。 |
| v13 `881e764` | Kimodo 走近时右手留在腰侧，站稳后用 1.40 s 抬到原预抓。30 条配对无走近碰盖，但抬手峰速 217–430°/s，全部拒收。 |
| v14 `21eaad8` | 沿用原生采样，平滑停稳至预抓之间的超限臂关节，速度/加速度上限 150°/s、900°/s²。各 9/10 合格，10001 和 10009 全通过，10006 因踝移 27.7–28.5 mm 超过 25 mm 被拒。 |
| v15 `1f02c60` | 锁定站定后的双脚，三款各 3/3 合格。00006/10006 踝移由 28.4 降至 0.31 mm，6.24 s 对握、9.02 s 抽手、12.08 s 双指回压，12.64 s 低于 1°。10 Hz 回看发现左脚先移约 15 cm，右脚随后跨约 75 cm，第二秒峰值约 1.20 m/s。 |
| v16 `1f02c60` | 参照 300 条 GRAIL 拼接步态的移动速度中位数 0.482 m/s，重新写步态提示词和时间窗。00006/10001 从 v14 的 0.663 降至 0.548 m/s，速度 P95 从 1.018 降至 0.778 m/s，实测接触待回传。 |
| v17–v18 `d9bc108` / `297b11a` | 用匹配的 GRAIL 步态关键帧约束 Kimodo，再修复支撑脚。00006/10006 移动均速 0.664→0.461 m/s，第二秒前进 0.92→0.58 m、峰值 1.20→0.71 m/s。首步约 29 cm，支撑脚保持贴地。脚底估计最大下穿 64→1.6 mm。已按每秒 10 帧看侧视。 |
| v19 `9e55ef1` | 骨盆沿笔记本中心线到正前方，目标朝向 0°，保留扇形起点。第二段腕部绕盖面法向调 15°。CPU Kimodo 生成 00006/10006 走近和 00015 桌前轨迹，00006 走近移动均速 0.437 m/s。翻腕时原采样仍有约 15° 骨盆偏转。 |
| v20 `6b596f8` | 锁定站定后的中心线和朝向。00015 桌前示范服务器复验通过。00006/10006 在 7.58 s 实夹、10.32 s 抽指、13.42 s 回压、14.24 s 稳定闭合。操作段骨盆倾斜峰值 4.35°，腰部运动学估计躯干倾斜 P95 约 25°。 |
| v21 `dbbb061` | 修正站稳后抬手碰盖。00006 两条和 00015 四条同类样本均通过 CPU 复验，步态和后续抓握关键帧一致。[00015 筛查](../data/laptop_grasp_data/walk_close/20261203_dbbb061_v21_clear_raise_00015/qualification.json) · [完整三视角](../data/laptop_grasp_data/walk_close/20261203_dbbb061_v21_clear_raise/00006_010023/contact_fixture_cpu_20hz_views.mp4) · [10 Hz 对比](../data/laptop_grasp_data/walk_close/20261203_dbbb061_v21_clear_raise/pregrasp_v20_v21_10hz.mp4) |

v14 的 00006/10001 实测在 5.96 s 对握、8.80 s 抽手、11.84 s 双指加载、12.40 s 进入 1°，底座最大位移约 2 mm。视频为规定身体轨迹、动态手指和自由笔记本的物理台架。[三视角视频](../data/laptop_grasp_data/walk_close/20261203_21eaad8_v14-bounded-raise/00006_010001/contact_fixture_views.mp4) · [配对筛查](../data/laptop_grasp_data/walk_close/20261203_21eaad8_v14-bounded-raise/qualification_seed10000_10009.json)

[v15 三视角](../data/laptop_grasp_data/walk_close/20261203_1f02c60_v15-planted-feet/00006_010006/contact_fixture_views.mp4) · [v16 参考视频](../data/laptop_grasp_data/walk_close/20261203_1f02c60_v16-reference-pace/00006_010001/reference_views.mp4) · [v17 三视角](../data/laptop_grasp_data/walk_close/20261203_d9bc108_v17-grail-guided-strides/00006_010006/reference_15hz_views.mp4) · [v18 三视角](../data/laptop_grasp_data/walk_close/20261203_297b11a_v18-grounded-strides/00006_010006/reference_15hz_views.mp4) · [v19 三视角](../data/laptop_grasp_data/walk_close/20261203_9e55ef1_v19-front-facing_cpu/00006_010006/reference_15hz_views.mp4)

[v20 完整走近与合盖实测视频](../data/laptop_grasp_data/walk_close/20261203_6b596f8_v20-stable-front/00006_010006/walk_and_close.mp4) 为 H.264，50 Hz、782 帧、15.64 s。实测底座位移 1.93 mm。另保留 [10 Hz 步态视频](../data/laptop_grasp_data/walk_close/20261203_6b596f8_v20-stable-front/00006_010006/walk_side_10hz.mp4) 和 [实测 NPZ](../data/laptop_grasp_data/walk_close/20261203_6b596f8_v20-stable-front/00006_010006/contact_fixture_gpu.npz)。

v20 实测走近均速 0.440 m/s，GRAIL 参考为 0.490 m/s。两者均无短于 12 cm 的碎步，左右平均步长差 0.165/0.391 m，骨盆倾斜 P95 为 14.32°/10.37°。GRAIL 原镜头起步时部分出画。[并排视频](../data/laptop_grasp_data/walk_close/20261203_6b596f8_v20-stable-front/00006_010006/walk_grail_comparison.mp4) · [300 条基线统计](../data/laptop_grasp_data/walk_close/20261203_6b596f8_v20-stable-front/00006_010006/walk_grail_comparison.json)

初选移动均速中位数 0.448–0.450 m/s，GRAIL 为 0.487–0.490 m/s。优化选集短步场景数由各 8 条降至 5/5/6，场景覆盖边界一致。[步态审计](../data/laptop_grasp_data/walk_close/20261203_3b19fc2_v20_gait_refined/gait_selected.json) · [10 Hz 对比](../data/laptop_grasp_data/walk_close/20261203_190b465_v20_frontal_gpu_walk/gait_selected_media/00006_grail_10hz.mp4)

三条步态异常样本均通过 CPU 接触筛查，子步力复算确认抽指和回压。00015/10034 的收步峰比 GRAIL 约晚 0.1 s。[同镜头 10 Hz 对比](../data/laptop_grasp_data/walk_close/20261203_a5cf842_v20_pace_physics_probe/00015_010034/walk_grail_same_view_10hz.mp4) · [实测报告](../data/laptop_grasp_data/walk_close/20261203_a5cf842_v20_pace_physics_probe/measured_pace_audit.json)

## 桌前训练与独立推理

桌前小试固定 00015、桌高 0.75 m、开角 75°。旧基线同 seed0、512 环境、2250 次，均断开示范推理。BC1000 用时 4:10:04，末次掌部先碰盖，终角 71.84°。BC2000 用时 3:19:53，末次外推至 0°，无实夹。

惩罚非指尖载荷，未夹先推过 3° 即终止。重置后五步 BC 权重从 8 降至 1，首步右臂误差降至 1.7°。1408 环境从头训 2250 次，用时 4:01:34。第 1000/2000/2250 次推理均未闭手，末次终角 74.87°。[实测 NPZ](../outputs/laptop_grasp_model/close_only/20261203_962d8c7_opposed_reset_b2000_n1408/independent_002250/00015_000.npz)

教师按对准和实夹暂停，身体与手指标签同帧。七条台架与 816 个在线窗口通过检查。修复进入 25 mm 对准区时的奖励下降。四步续训恢复优化器，BC 系数从 0.5000 降至 0.4985。

`0288d4e` 加强三指对准、实夹奖励和右手闭合 BC。第 1100 次 CPU 推理实夹后在 39.3° 脱离，未翻腕。第 1200 次 GPU 实夹后停在 47.8°。`c7e7014` 将撤手同步到实测 ≤30°，以实测双指位置塑形回压。

v20 本地 16 环境验证训练入口、BC 归零和断开示范推理。256 环境补试在服务器恢复后停止，保留至第 200 次权重。GPU 1/2 测 512、1024、1408 环境后选 1408，实测峰值 7607/7806 MiB，按慢卡估计约 4 小时 8 分。两卡以同一参考从头跑 BC1000/BC2000。

第 50 次两组终角约 74.92°。第 250 次 BC1000/2000 在 1.80/2.20 s 实夹，最低 10.92°/2.30°，均止于抽指前。复算低角度教师标签分别有 417/367 步要求张手，学生均持续闭手。已准备低开角张手标签加权并验证损失梯度。第 500 次复检和第 2250 次视频已排队。[BC1000 视频](../outputs/laptop_grasp_model/close_only/20261203_190b465_v20_gpu_pair/bc1000_n1408/independent_000250/00015_000_24hz_views.mp4) · [BC2000 视频](../outputs/laptop_grasp_model/close_only/20261203_190b465_v20_gpu_pair/bc2000_n1408/independent_000250/00015_000_24hz_views.mp4)

第 250 次实测在 3–30° 时，右手输出均值离张手阈值至少 5.50/4.23 个探索标准差。第 500 次 BC1000 回退到未实夹。新增无参考采样推理以核对探索轨迹中的抽指、翻腕和回压，按空闲卡排队。[BC1000 第 500 次 NPZ](../outputs/laptop_grasp_model/close_only/20261203_190b465_v20_gpu_pair/bc1000_n1408/independent_000500/00015_000.npz)

第 500 次 BC2000 在 1.78 s 实夹、7.24 s 抽指、8.30 s 翻腕到位。双指距回压目标至少 20.8 cm，终角 12.36°。旧教师随后给出撤离标签。教师按实测抽手、翻腕、回压逐段推进的改版通过 CPU 接入测试，已排队从 500 续训至 750 次。[视频](../outputs/laptop_grasp_model/close_only/20261203_190b465_v20_gpu_pair/bc2000_n1408/independent_000500/00015_000_24hz_views.mp4) · [时序复算](../outputs/laptop_grasp_model/close_only/20261203_190b465_v20_gpu_pair/bc2000_n1408/independent_000500/offline_transfer_clock_comparison.json)

第 750 次 CPU 独立复查中，BC1000 未夹先推，BC2000 翻腕后仍无双指回压，终角 16.97°。NPZ 中 PhysX 子步力通过复算。采用新教师时序的 32 环境 CPU 补试续训至 650 次，推理停在未夹，终角 74.96°。[第 750 次 NPZ](../outputs/laptop_grasp_model/close_only/20261203_190b465_v20_gpu_pair/bc2000_n1408/independent_000750_cpu/00015_000.npz) · [补试 NPZ](../outputs/laptop_grasp_model/close_only/20261203_1d15947_bc2000_transfer_cpu_n32/independent_000650_cpu/00015_000.npz)

第 1000 次 BC2000 的 8 次采样中，7 次实夹，3 次在 3.8–5.9° 抽指，双指回压为零。示范在 17.4° 抽指。隔离短试把首段进展奖截在 20°，增加 12 cm 距离尺度的回靠信号，保留实测接触门槛。[采样复核](../outputs/laptop_grasp_model/close_only/20261203_190b465_v20_gpu_pair/bc2000_n1408/independent_001000_cpu_sampled/measured_transfer_summary.json) · [接触旋量研究](https://arxiv.org/html/2607.00033v1)

第 1050 次未夹先抬盖至 122.76°。同权复跑前 46 步动作一致，新判定在 0.92 s、78.21° 终止。[同权复跑](../outputs/laptop_grasp_model/close_only/20261203_d7ef014_bc2000_transfer_cpu_n96_overlay/independent_001050_cpu_opening_guard/comparison.json)

开盖约束下，第 1100 次在 17.2° 抽指，第 1150 次采样 5/8 抽指，翻腕侧偏 28–38 cm。第 1250 次侧向奖励试验抽指 2/8，提高高开角 BC 后为 4/8，均无回压。[回压位置](../outputs/laptop_grasp_model/close_only/20261203_e9c096d_bc2000_opening_guard_cpu_n96/return_geometry_1150.json)

原 BC2000 第 1500 次的九次实夹前均提前抬盖。真实状态的冻结解码复算最大误差 1.91e-6。按回靠进展给分后，第 1350 次三个翻腕样本的最佳双指误差 8.8–10.7 cm，仍无回压。空载近盖翻腕对照已启动。[解码方向](../outputs/laptop_grasp_model/close_only/20261203_e9c096d_bc2000_opening_guard_cpu_n96/independent_001100_cpu_decoder_record/decoder_direction_sweep.json) · [回放](../outputs/laptop_grasp_model/close_only/20261203_f18b7f2_bc2000_return_progress_cpu_n96/independent_001350_cpu_sampled/00015_001_cpu_20hz_views.mp4) · [势函数研究](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf)

## 当前缺口

CPU 台架按样本桌高创建，三款各两条边界候选通过。留出预检覆盖每款 100 场和 16 组边界，开角漂移峰值 0.062°。[重置审计](../outputs/laptop_grasp_model/walk_close/20261203_190b465_sector_reset_preflight/physical_reset_audit.json) 仍需桌前学生独立成功和完整策略的 300 场留出验收。
