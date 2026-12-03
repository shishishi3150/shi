# MATD3-PS-Team 实现说明

## 场景与五组配置

任务使用当前 55 × 55 m 场景。六艇在岛礁下方随机出生，每局最左、最右艇的实际横向跨度为 15 m，椭圆中心为 (23.5, 13.5) m，纵向半轴为 3 m。红船从 (16, 27) m 航行到 (48, 40) m，弧线振幅 0.142 m，接近 R3–R4 连线中点。R1–R4 的圆心和半径分别为 (14, 19)、1.5 m，(25.5, 21)、1.7 m，(26, 36.5)、2.1 m，以及 (41, 32)、1.6 m。USV 外圈为 4.0 ± 0.5 m，AUV 内圈为 2.8 ± 0.4 m。每圈最大角隙为 160°，最小凸包裕度为 0.25 m。

回合最多 600 步，每步 0.30 s，以 10 个 0.03 s 子步积分。双圈安全达标满 3 s 时记录首次成环。红船实际到达后按当前双圈与最近 10 步中至少 8 步安全有效结算。碰撞、越界和数值异常保留原终止规则。训练、可视化、部署和独航检查从同一场景模板读取地图和物理配置。

| 组别 | I1 可达域 VO 与内化 | I2 低秩调制 | I3 分层团队价值 |
| --- | ---: | ---: | ---: |
| Base | 0 | 0 | 0 |
| Full | 1 | 1 | 1 |
| w_o_I1 | 0 | 1 | 1 |
| w_o_I2 | 1 | 0 | 1 |
| w_o_I3 | 1 | 1 | 0 |

五组共用 `cooperative_six_vessel_team_v1`、`reachable_vo_low_rank_anchored_v1` 和 `shared_auv_local_v3`。相同任务、奖励、观测、动作、schema 和架构配置哈希写入运行清单。Full 对 Base 用来比较整个方案，Full 对每个 `w_o_Ij` 用来比较其余两项启用时对应机制的贡献。历史 v4 入口保留原来的多头 Actor、VO、延迟补偿与 JointHistory。

## 奖励

团队每步取六艇真实奖励均值。账本仍为 `distance`、`angle`、`velocity`、`safety`、`terminal`，权重和各项原始尺度沿用场景配置。令 `M = 0.8 w_d q + a + v`，其中 `q` 是原带外距离质量，`a` 是原角度质量与 close 调制项，`v` 是原跟速项，`p` 是本步带外误差改善量除以 0.12 m 并限幅到 [−1, 1]。旧式主过程分为 `dt × beta × (M + 0.2 w_d p)`，旧进展用当前红船位置评价两帧。新进展使用各帧自己的红船位置。

双圈当前通过几何和任务净空时仍支付原量级 `dt × beta × (M + 0.2 w_d p)`。其余状态支付 `dt × beta × [0.2(M − 3.8) + 0.2 w_d p − 0.2 V]`。缺口 `V` 是两层径向、角隙、凸包超限量经 `x/(s+x)` 变换后的最大值，尺度分别为对应径向容差、40° 和 0.25 m。缺员或退化几何令 `V=1`。坡道 `beta=min(1,0.2×step)`。动作平滑按实际执行的归一化 F/M 计算，两时刻的差先除以 2 再求平方均值，系数为 `−dt × 0.1`。首步缺有效前动作时为 0，最大成本为每步 −0.03。

成功 +35，失败 −35，团队均值计一次。安全失败步保留原清除几何过程分逻辑，其余失败步沿用原清除当步正过程分逻辑。先前真实得到的分数照常累积。角度、缺口、导航成本和平滑都有子账本，报表同时记录未折扣和 gamma=.99 折扣累计。

完整账本复现了艇体仍安全、两圈都错位且停留在 R1 旁的反例。原持续导航罚分叠加后，600 步折扣回报低于即时失败。当前局部修正仅在进行中的未达标状态按 `35×(1−gamma)` 预算约束团队静态过程亏损与导航罚分的合计。进展、动作平滑照常计算，合格步和终止步沿用原导航项。日志保存原导航成本、实际支付成本和缩放系数。

R1 反例的实际最小艇体净空约为 0.382 m。持续错位的折扣回报从 −50.83 调至 −34.99，同一状态的即时失败结算为 −35.29。在另一组使用真实导航成本的构造中，400 步固定错位为 −36.97／−8.94，持续向正确半径接近并保持为 326.47／33.41，即时碰撞为 −35.10／−35.10，即时越界为 −35.05／−35.05。每对数值顺序为未折扣／折扣，逐步改善案例只累计过程分。

下表由真实奖励入口复算。构造状态省略导航和平滑成本，进展为零且 beta 为 1。表中数值用于回归核对。

| 状态 | 旧过程分/步 | 新过程分/步 |
| --- | ---: | ---: |
| 名义半径、两圈 120° | 1.127451 | 1.127451 |
| 两圈半径都大 2 m | 0.915611 | −0.092878 |
| 两圈超合格带 0.05 m | 1.113447 | −0.011977 |
| 两圈最大角隙 170° | 0.955121 | −0.048976 |
| 两圈方位 0°、60°、120° | 0.619503 | −0.158099 |
| 仅 USV 合格 | 1.020462 | −0.071908 |

含原坡道的 400 步构造中，有效保持过程分为 448.7255，加成功结算为 483.7255。固定半径错误大 2 m 的过程分从旧值 364.4131 变为 −36.9654。实际环境仍计导航成本，几何回归分数独立于策略成绩。

## 信息边界与训练

| 数据 | 来源、单位与掩码 |
| --- | --- |
| 本艇与地图 | 活动、艇型、航向正余弦、艇体轴速度和偏航按各自物理上限归一；目标局部位置、边界距离、四个岛礁局部位置与中心净空按地图宽度归一；上次实际 F/M 按艇型限幅归一，另有有效标志；剩余时间按任务时域归一。 |
| 队友消息 | 每个已送达、未过期的数据包提供艇型、潜浮标记、本艇坐标系相对位置和相对惯性速度、fresh 标志与消息年龄。位置除以地图宽度，速度除以 1.5 m/s，年龄除以 12 s；缺失项按掩码清除。接收和发件索引在缓存层使用。模型以同一个消息网络编码并按艇型掩码均值池化，同时保留有效数量。 |
| 局部任务特征 z | 半径有符号偏差和带外误差按名义半径归一，接近率与相对速度除以 1.5 m/s。使用当前本艇位姿把本艇坐标中的目标测量还原到惯性坐标，以相邻实际时间的两帧估速，扣本艇速度再转回本艇坐标。估速按红船物理速度界限裁剪。每局重置缓存，首帧速度为零并给有效标记。两层几何仅在本艇和已送达消息凑足三艇时各自计算，缺失时给可用标志。净空除以 5 m 后裁剪，包含本艇可用地图与安全对象；队友覆盖率和平均年龄来自本艇缓存。 |
| 全局 Critic state 和 b | 原 85 个全局字段保留训练中的艇体、红船、岛礁、时间及最近有效位。新增 12 个上一实际归一化 F/M、6 个对应有效位、13 个瓶颈特征。b 包含每层径向、角隙、凸包缺口，各层有效及全员在线标志、实际最小净空除以 5 m 后裁剪、安全标志和双环有效标志。两类 Critic 使用同一输入。 |
| I1 广播 | 六艇各广播活动位、当前位置 [m]、纵侧向速度 [m/s]、偏航率 [rad/s] 与艏向 [rad]，加 5 个聚合目标位置、因果估速及有效字段，共 47 维。协调器另接当步联合 F/M。正式训练中协调器有全部当前联合动作。部署中可用 `command_available` 标记漏收动作，对应艇的当前物理位置仍来自合法广播。 |

Actor 的 98 维由本艇及地图 29、z 24、队友集合 45 组成。两个艇型各使用一个 256→256 单头 Actor；Critic 为两个独立团队标量。每组共用均匀回放、gamma=.99、7 步、tau=.005、batch=256、warmup=10000、策略延迟 2 和原 Adam 学习率 1e−4／2e−4。保留原探索、目标噪声、巡航平衡动作 bias、Huber 和梯度裁剪。

回放逐条保存名义及执行 F/M、单步六艇奖励向量、折扣团队和、当前与第 k 步局部观测和 z、全局状态与安全广播，以及掩码和投影诊断。训练计算 `R_k + gamma^k × bootstrap_mask × min(Q1_target,Q2_target)`。目标策略、噪声、投影与 Q 读同一个第 k 步快照。真实任务截止与失败终止直接用 `R_k`，外部采样切片使用真实最后快照引导。两个 Actor 优化器共用一次联合反传，冻结 Q1 权重并保留动作梯度。Critic 拟合实际执行的物理动作，内部按艇型限幅归一一次。

## 三项机制

### I1 异构动力学可达域 VO 与安全内化

每个候选按恒定物理 F/M 用生产 3-DOF 积分器预测 6 s，即 20 个控制步和 200 个积分子步。红船当前估速线性外推，首帧按静止预测并额外扩 0.25 m。未知下一步的波浪按静水预测，水面艇的外包盘加 0.10 m；量测和物理预留分别为 0.10 m 和 0.15 m，真实礁浅滩缓冲为 0.4 m。先验证名义动作。用 9×9 归一化网格和制动／转向候选，按动作变化平方距离与近并列的 VO 碰撞时间排序。按最早风险优先修复，最多 2 轮、256 次候选预测。

扫掠检查涵盖四礁、边界、红船、同层和垂向可能接触的跨层艇。最终一次同步联合检查决定可行标签。无可行解时输出应急制动和偏航阻尼；该动作通过最终联合复核才标为可行。无队友动作广播时用当前量测中心及按物理最大平动速度增长的可达盘，只向有控制权限的艇下发动作。输出中的 `controlled` 为下发掩码，`missing_commands` 为涉及缺失广播的活动艇。

环境执行、7 步 target 和 Actor 更新都调用同一个 Numba CPU 函数。环境只在执行前投影一次。Actor 的 Critic 前向用投影动作，梯度采用恒等 STE 代理。内化标签在当前 Actor 更新时重算，只有活动艇、归一化改变量超过 0.001、最终联合可行且未触发不可行 fallback 的艇进入两维动作 MSE，权重 0.5。I1 关闭时安全映射为恒等映射，内化为零。

### I2 任务条件低秩调制

每个艇型在第二个 256→256 隐藏层加 `U diag(tanh(H(z))) V`，秩 4，超网络隐藏宽 64，比例 1。U、V 小幅非零初始化，H 末层初始化为零，初始有效权重增量为零。共同模块用命名种子生成。I2 关闭时使用同一套集合特征和 z；动态分支随开关移除。目标网络、保存、导出都使用同一策略结构。

### I3 锚定分层团队 Critic

两套独立网络各自输出 `Q0 + singles + pairs + triples + eta(b) × cross`。动作锚点按两艇型均设为归一化 (0, 0)。单艇项作锚点差分，同环 pair 与 triple 取相应差分因子的低秩乘积，跨环项相乘两个整环编码与各自锚定编码的差。任一参与因子回到锚点时，相应项归零。跨环门为 sigmoid，分项统计包括原跨环项、门值和门控后的幅度。上下文隐藏宽 128，子分支宽 64，交互秩 16。I3 关闭使用 284→284 普通团队 MLP，保留相同 s、b 和联合动作。TD3 取两套完整团队 Q 的最小值。

## Windows PowerShell 命令

短跑用临时目录和工程专用小 batch。单组与矩阵命令使用正式默认超参数。运行前从项目根目录进入 PowerShell。

```powershell
python check_config.py --experiment Full
python -m scripts.cloud_preflight --experiment Full --device cuda
$check = Join-Path $env:TEMP ("shi_team_check_" + (Get-Date -Format yyyyMMdd_HHmmss))
python -m scripts.validate_team --output $check --cuda
python -m scripts.visualize --preview --experiment Base
python -m scripts.train --experiment Full --seed 0 --steps 100000 --device auto
python -m scripts.train_matrix --seeds 0 1 2 --steps 100000 --device auto --runs-root outputs/team_matrix
```

这组命令对每个组和训练种子的 `best.pt` 使用相同的 100 个留出场景种子。训练内部验证默认从 1000000 起，选择优先级依次为成功率、安全失败率、有效保持时长和折扣回报。

```powershell
$groups = 'Base','Full','w_o_I1','w_o_I2','w_o_I3'
$evaluations = foreach ($group in $groups) {
    foreach ($seed in 0,1,2) {
        $checkpoint = "outputs/team_matrix/$group/seed$seed/best.pt"
        $evaluation = "outputs/team_held_out/${group}_seed$seed"
        python -m scripts.evaluate --checkpoint $checkpoint --episodes 100 --base-seed 2000000 --suite nominal --output "$evaluation.csv" | Out-Host
        if ($LASTEXITCODE -ne 0) { throw "Evaluation failed for $group seed $seed" }
        $evaluation
    }
}
python -m scripts.export_comparison --runs $evaluations --output outputs/team_comparison
python -m scripts.quxian --runs-root outputs/team_matrix --seeds 0 1 2
python -m scripts.visualize --experiment Full --seed 0 --best --runs-root outputs/team_matrix
python -m scripts.export_policy --checkpoint outputs/team_matrix/Full/seed0/best.pt --output outputs/team_full_policy.zip
```

导出的 ZIP 提供 `TeamDeployment`、测量接口和机制配置。策略 checkpoint 支持同机制的 `--warm-start`，启动时重新创建训练 Critic、优化器与 replay。历史同场景策略可用 `scripts.visualize --legacy --checkpoint ...` 打开。正式训练达到指定步数时执行最后一次验证，回合中途达到预算时也会生成可供留出评估的 `best.pt`。

## 主要文件

| 文件 | 修改 |
| --- | --- |
| `configs/team_mechanisms.yaml`、`usv_env/config.py`、`check_config.py` | 五组、共用机制默认值、不同版本和完整配置哈希。 |
| `usv_env/environment.py`、`history.py`、`observation.py`、`team_observation.py` | 共用 98/116/47 维合同、因果缓存、真实执行动作与外部截断末帧。 |
| `usv_env/reward.py`、`task.py` | 时间对齐的半径进展、无效区及导航预算、动作平滑、几何缺口与交错诊断。 |
| `usv_env/reachable_vo.py`、`dynamics.py`、`dynamics_kernel.py` | 新联合安全算子、候选和扫掠检查，复用正式环境积分。 |
| `matd3/team_agent.py`、`team_networks.py`、`replay_buffer.py` | 共享单头、两类团队 Twin、7 步目标、STE、内化监督和回放对齐。 |
| `matd3/checkpoint.py`、`deploy.py`、`scripts/export_policy.py` | 严格区分版本、保存模型目标 Actor、独立部署包及动作有效掩码。 |
| `scripts/train.py`、`train_matrix.py`、`cloud_preflight.py` | 五组训练和多种子入口、短跑隔离、设备探针。 |
| `scripts/evaluate.py`、`research_evaluation.py`、`visualize.py`、`validate_scene.py` | 评估、原 Pygame 窗口及场景复算接入正式机制配置。 |
| `scripts/csv_logging.py`、`experiment_data.py`、`experiment_identity.py`、`quxian.py`、`export_comparison.py` | 奖励分账与机制日志、同条件校验、五组曲线和留出结果。 |
| `scripts/validate_team.py` | 五组短训、固定留出评估、绘图入口、Pygame 走帧、CPU/CUDA 学习链及解压后部署校验。 |
| `tests/test_team_reward.py`、`test_team_mechanisms.py`、`test_reachable_vo.py` | 新奖励数值与反例、五组开关、7 步和设备差分、I1 可行性与监督标签。 |
| `tests/test_cloud_preflight.py`、`test_compute_budget.py`、`test_formation_learning.py`、`test_non_reward_repairs.py` | 历史探针、容量、旧训练链和旧策略目录使用显式 legacy 入口。 |
| `tests/test_simple_launch_defaults.py`、`test_training_curves.py`、`test_training_speed_equivalence.py`、`test_training_storage.py` | 默认五组启动、历史曲线及速度回归、固定预算中途结束的正式 best 策略。 |
| `README.md`、`docs/team_matd3.md` | 更新运行入口、实现与验证记录。 |

## 已运行的验收

工作区起始时没有 Git 元数据。源码校验以本地留存的 101 文件快照为基准，起始源码 hash 为 `9e9e36927a00c66edcf4d9c83ae07b2ceb3a705abc8ce2df08892d61092b5def`。场景模板、默认模板引用、出生配置代码、红船制导代码及 Pygame 渲染文件与快照逐字节一致。五组各核对种子 0–4，六艇出生坐标、初始艏向和 101 个参考曲线采样点一致。种子 0 在历史及正式入口的 Pygame 初始帧均为 1200 × 800，像素逐一相同。

`python -m pytest -q -ra --tb=short` 通过 611 项。覆盖 I1 红船、R1/R4、同层对向、跨层分离、不可行、子步穿透、漏收动作、执行动作和回放吻合，及在线重算的可行内化监督。I2 检查同类排列、消息置换、估计器 reset 和梯度。I3 检查锚点零化、分支的动作支持、Twin 独立参数和六艇动作的梯度。还验证了 7 步尾段、任务终止跳过 target 计算、外部截断引导，以及 CPU/CUDA 的策略、两个 Q 和策略梯度数值。

五组均在 CPU 进行了 36 步采样和 25 次更新。Base 和 Full 在 RTX 4060 Laptop GPU 重复了相同工程短跑。共用配置哈希一致，监测到的输入、动作、奖励和网络诊断均有限，`latest.pt` 和 `best.pt` 通过严格读取。Full 另完成同机制 14 步 Actor warm start。五组统一留出种子 2000000 的结果均如实记为失败，w_o_I1 是礁碰撞，其余四组是红船到达而双环条件未达标。正式策略表现需由后续正式训练和多种子评估确定。

Base 与 Full 的 ZIP 分别解压到隔离目录，四个控制步的部署动作逐元素匹配真实环境执行动作。可视化走了 3 帧原 Pygame 窗口，零命令预览运行至红船实际到达。五组比较和仅供工程验收的短跑绘图入口也已运行。正式矩阵对训练种子 0、1 预生成了共十份配置。

| 组别 | 单 Actor 参数 | 单 Critic 参数 | CPU 更新均值 (ms) | CUDA 更新均值 (ms) | CUDA 分配峰值 (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 97,346 | 117,861 | 6.25 | 23.60 | 74.18 |
| Full | 101,254 | 118,084 | 22.22 | 71.52 | 74.43 |
| w_o_I1 | 101,254 | 118,084 | 18.86 | | |
| w_o_I2 | 97,346 | 118,084 | 20.75 | | |
| w_o_I3 | 101,254 | 117,861 | 10.56 | | |

两类 Critic 的参数量相差约 0.19%。短跑为 batch 8，含首次加载开销，CPU 为 i9-13980HX，PyTorch 为 2.11.0+cu128。Full CPU 中 I1 环境、target、Actor 总计分别为 0.3862、0.0621、0.0070 s。CUDA 分配峰值为 PyTorch 统计，I1 在 CPU 上执行。三项耗时独立记录。短跑 Full 的两次名义风险触发发生于环境采样，实际内化监督和不可行 fallback 由构造回归触发验证。

每种艇在最大／零纵向、侧向 −上限／0／上限、偏航率 −上限／0／上限组成的 18 个静水初态上试验。最大制动至纵向速度 0.02 m/s 内或跨过零的实测时间为 USV 4.8 s、AUV 2.1 s。向两个方向用满偏航力矩转过 90° 的最坏采样耗时分别为 5.7 s、4.8 s。6 s 预测窗按这些有限算例保留。这个可行性标签描述所选恒定动作和当前量测下的有限时域模型。

## 场景安全与奖励阈值

128 个出生种子的实际水平跨度都为 15.0 m，最小艇体净空为 0.615 m。三次红船独航均在 135.9–136.2 s 到达，无碰撞与出界。实际航程为 34.399–34.419 m，参考弧长 34.54107 m，最大横向误差为 0.036 m，最小岛礁净空为 2.258 m，最大航速为 0.282 m/s、最大偏航角速度为 0.161 rad/s。种子 2 出现了 12 次超过 0.02 rad/s 阈值的偏航方向切换，弧长进度保持单调。

参考航线按约 0.05 m 取 692 个点。名义半径等边构型的安全朝向比例为 USV 68.2%、AUV 86.4%，最窄采样点仍分别有 26.7%、39.2% 的朝向达标。逐点择优后的最小净空分别为 1.354、1.413 m。85°／115°／160° 等非均匀构型也在各采样站找到安全朝向，名义半径下的凸包裕度大于 0.25 m。这些结果是静态几何可行性，连续编队的动力学可达性仍待正式训练后验证。

- `peer_spacing_m=4.0` 按同层中心距离计。名义等边内圈相邻中心距为 4.85 m。内圈半径 2.8 m、角隙 85° 的合格构型对应中心距约 3.78 m，原间距项会对该形状收费。
- `reef_warning_clearance_m=2.5` 高于任务 0.3 m 最低安全净空。沿线的名义等边构型，以点艇体估计仍约有 18.6% 的 USV 站点和 28.0% 的 AUV 站点在每个朝向都会有艇进入 2.5 m 预警区，主要瓶颈在 R3 附近，弧长约 13.05 m。原阈值和权重照常生效。

场景、CPU/CUDA 短跑及总回归输出保存在 [validation/team_matd3](../validation/team_matd3/)。
