# 3D-PDSE 功能设计

## 1. 系统定位与目标

3D-PDSE 是面向医学相关研究与原型验证的人体姿态检测和骨骼估计系统。系统分别支持 RGB 与 RGBD 输入，完成关键点识别、姿态识别、骨架构建和扩展骨骼估计，并为姿态偏移、运动范围及骨骼弯曲程度分析提供基础数据。

系统以可独立运行和测试的模块交付，可供命令行调用，也可包装为 FastAPI 服务供 3D-VisualPanel 等外部应用使用。本文定义功能与交互边界，不限定算法、模型、设备品牌和具体代码实现。

### 初版实现范围

初版仅开发第一阶段的基础分析模块，以单人 RGBD 录制数据为输入，打通独立分析模块、命令行调用和结构化结果保存。

- 输入：RGBD 录制文件及分析所需的标定信息，优先支持已验证的兼容 MKV 记录。
- 分析：读取对应帧，完成关键点识别及基础骨架结果组织，保留关节置信度或质量等级、有效状态、骨架定义、坐标系与单位。
- 调用与输出：通过独立模块和命令行重复执行分析，保存带帧标识、采集时间及模型配置的结构化结果；区分无人、部分结果、输入异常和分析失败。
- 初版不要求完成 RGB 模型、静态图像输入、FastAPI、实时会话、交互式可视化或扩展骨骼与指标分析。

下文及第 7 节保留完整功能规划和验收目标。后续逐步增加单张 RGB、单组 RGBD 静态数据、自动标注和单次服务调用，再扩展实时相机、连续分析、轨迹及指标。单组 RGBD 静态数据指相互对应的彩色图像、深度图像及必要的标定信息。本文的标注指自动可视化标注，人工标注、编辑与数据集管理不列入当前功能范围。

## 2. 输入与使用场景

### 2.1 RGB 路径

- 接收单张彩色图像、彩色视频或相机实时彩色画面。
- 识别图像中的人体与二维关键点，输出二维姿态和骨架。
- 具备相应能力的模型可进一步输出相对三维关键点、三维姿态或骨骼估计；连续输入的轨迹能力按模型和分析流程声明。输出应说明尺度依据、坐标系及估计质量，不支持的能力应明确标记。
- 区分人体相对坐标下的三维姿态与场景中的绝对位置；无充分尺度或定位依据时，不承诺真实尺寸和全局运动轨迹。

### 2.2 RGBD 路径

- 接收对应的彩色图像和深度图像，支持已录制数据和 RGBD 相机实时采集。
- 输入包含帧对应关系、时间信息、深度单位及必要的相机标定信息；系统检查缺失、不同步或无法对齐的数据。
- 根据方法能力使用深度数据及标定，或联合使用彩色与深度，估计带物理尺度的三维人体关键点及姿态；连续输入的运动轨迹按相应能力提供，不要求所有方法同时使用 RGB 与深度进行融合推理。
- 分别校验输入数据完整性、模型推理所需数据和标注投影所需数据；彩色画面可用于预览或叠加，不能将缺少某一显示能力等同于核心推理失败。
- 识别深度缺失、遮挡和异常深度，保留相关质量标记。体表深度观测与内部关节中心估计应有明确区别。

### 2.3 主要场景

- 静态姿势评估：标准站姿、正面、侧面及背面观察。
- 动态姿态观察：躯干屈伸、侧弯、转动和四肢活动等动作。
- 离线研究：对图像、视频和 RGBD 记录重复分析与结果对比。
- 联调与展示：向可视化前端提供同步画面、关键点、骨架和分析结果。

当前范围以单人、单输入源为主，连续输入中保留同一人体的跨帧关联能力。多人分析作为候选扩展，不因底层 SDK 可返回多人而自动纳入验收；多相机融合、跨相机关联与场景定位不属于当前项目范围，如需支持应另行设计。

## 3. 核心功能

### 3.1 人体关键点识别

- 检测人体，估计头颈、躯干、上肢、骨盆和下肢的关键点。
- 按模型能力提供二维图像坐标及可用的三维坐标，分别记录置信度或质量等级、可见性及有效状态；模型未提供的信息应标明未知或不支持，不能将这些概念互相替代或伪造默认值。
- 在连续输入中关联同一人体与关键点，形成带时间信息的运动轨迹，并标记丢失、重新检测和轨迹中断。
- 对检测失败、局部遮挡和缺失关键点给出明确状态；如进行补全，需标明补全来源。
- 明确每种输出骨架的关键点名称、左右侧定义、连接关系和版本，避免不同输入路径或模型之间语义混淆。

### 3.2 姿态识别与骨架构建

- 根据关键点及统一连接关系构建人体骨架，覆盖头颈、躯干、骨盆与四肢。
- 输出身体节段方向、关节角度和整体姿态描述；支持站立、屈伸、侧弯等预定义姿势或动作状态的识别。
- 姿态类别需有清晰定义，无法可靠判断时输出未知或低质量状态。
- 连续输入支持姿态与角度随时间变化的分析，并保留未经平滑与经过处理的数据来源说明。
- 骨架连接的完整性不等于所有关键点均有有效观测；展示和分析应保留缺失与推断状态。

### 3.3 扩展骨骼估计

- 在基础人体骨架上，支持进一步估计身体节段、关节中心、骨盆方向、躯干轴线和脊柱参考线等结构。
- 为扩展点、虚拟关节或拟合曲线记录定义、依据及质量信息，区分观测点、模型推断点和几何构造点。
- 支持将关键点约束为结构一致的骨架，并记录必要的人体尺度或个体校准信息。
- 扩展骨骼结构应与基础关键点结果分别输出，允许独立评估和逐步增加能力。
- 内部骨骼与逐椎体结构属于推断结果，不能将稀疏躯干关键点直接视为真实椎体位置。

### 3.4 姿态与弯曲程度分析

- 支持肩部与骨盆不对称、躯干倾斜、头部前伸、关节活动角度及运动范围等指标。
- 对具备相应结构估计和数据质量的输入，支持躯干或脊柱参考线的侧向偏移、弯曲角度和曲率等研究指标。
- 每项指标明确参考平面、计算对象、定义、单位、适用姿势及所需关键点；不满足条件时输出不可计算及原因。
- 支持单帧测量和时间序列统计，例如角度变化、最大活动幅度及有效数据比例。
- 体表姿态指标、骨骼模型估计和影像学指标需分别命名；未经对应验证，不将体表弯曲角度命名为临床 Cobb 角，也不自动给出骨骼畸形诊断。

## 4. 运行与调用方式

### 4.1 独立模块

- 核心分析能力可脱离前端与 Web 服务运行。
- 对 RGB 与 RGBD 提供一致的任务生命周期和结果约定，允许能力与结果字段因输入条件而有所差异。
- 支持选择输入类型、分析功能、骨架定义及相关配置，保留运行所用配置，便于复现。
- 相机输入支持选择设备、RGB/RGBD 采集模式及受支持的分辨率、深度模式和帧率；对不支持的配置组合明确报错，不静默切换模式。
- 连续分析采用有界缓冲，明确等待、背压或丢帧策略，并反馈采集与分析速率、延迟和丢帧情况；不默认承诺固定实时帧率或零延迟。
- 相机断连、输入切换、会话重启及时间不连续时，重置或隔离相应的跟踪与滤波状态，防止旧结果混入当前分析。

### 4.2 命令行调用与测试

- 支持指定图像、视频或 RGBD 记录，执行分析并将结果保存到指定位置。
- 支持分析实时相机输入、结束采集和保存会话结果。
- 支持检查输入完整性、查看运行状态和错误原因。
- 支持使用固定样例重复运行，检查关键点有效性、结果结构及指标输出；有参考标注时，可评估位置误差、角度误差和重复测量一致性。
- 保留可选的结果预览或叠加画面输出，用于算法调试和人工检查。

### 4.3 FastAPI 服务

- 可将核心模块包装为 FastAPI 服务，对外提供与命令行一致的分析能力。
- 支持提交离线分析任务、查询进度、获取结果和取消任务。
- 支持创建与结束实时分析会话，查询相机及会话状态，并持续提供结果。
- 提供可用设备、采集模式、输入类型、模型能力、骨架定义、指标及运行能力的查询。
- 明确输入错误、设备不可用、分析失败和部分结果等状态，供调用方处理。
- 服务层负责外部调用和会话管理，核心分析功能不依赖前端页面或 HTTP 请求环境。

## 5. 输出与数据约定

一次分析的结果按适用的任务、会话和帧组织，区分公共必需信息与按能力提供的结果；并非每种模型或分析流程都必须输出所有结果类别。

| 类别 | 主要内容 | 要求 |
| --- | --- | --- |
| 输入与时间 | 输入类型、任务或会话标识（如适用）、帧标识、采集时间戳；视频保留原始时间轴 | 必需 |
| 执行与检测状态 | 成功、部分结果、无人、不支持、输入条件不满足或计算失败，以及具体原因 | 必需 |
| 可复现信息 | 模型或算法版本、实际配置、处理记录及必要的设备信息 | 必需 |
| 空间定义 | 图像尺寸、坐标原点与轴方向、单位、尺度依据及标定标识 | 存在相应空间数据时必需 |
| 人体与关键点 | 人体标识、关键点名称、二维或三维坐标，以及模型提供的置信度、可见性和有效状态 | 按能力提供 |
| 骨架与扩展结构 | 骨架定义及版本、连接关系、身体节段、旋转、模型参数、扩展点或曲线及估计来源 | 按能力提供 |
| 分析结果 | 姿态状态、关节角度、对齐与弯曲指标、轨迹及不可计算原因 | 按启用功能提供 |
| 运行质量 | 缺失与异常情况、处理耗时、延迟、丢帧和有效数据比例 | 按输入及运行方式提供 |

不同模型保留各自的骨架定义和版本，不强制统一为固定数量的关键点；跨模型映射须有明确的语义对应关系。二维、相对三维和带物理尺度的三维结果应分别标明。

原始推理结果与平滑、补全、约束后的结果应可区分，后处理结果记录来源和处理配置。置信度、可见性及有效性分别表达；未知或不支持的信息保留明确状态，不将“有坐标”视为“可靠观测”。

同一帧的画面、深度数据与分析结果应可准确关联。采集时间与处理完成时间应区分记录，避免将推理延迟误认为人体运动时间。

结果支持保存和导出；原始数据记录应可配置，并保留输入与结果之间的对应关系。涉及人体图像的数据保存与访问范围应由使用者明确控制。

## 6. 与 3D-VisualPanel 的边界

- 3D-PDSE 负责采集接入、人体识别、骨骼估计、指标计算及结果管理，并按能力生成可保存的二维标注图和深度预览。
- 3D-VisualPanel 负责操作入口、画面交互式叠加、图层开关、三维骨架与指标可视化及回放交互；依据后端提供的骨架定义、坐标约定和质量信息展示结果。
- 系统提供相互关联的画面与结果，以及运行状态、坐标定义和骨架说明，支持前端同步显示。
- 两个仓库独立维护，通过明确且可版本化的数据约定协作；前端不承担核心姿态分析计算。

## Implemented IMU-assisted floor reference

The calibration workflow exposes current acceleration, angular velocity, camera default-down (+Y) tilt relative to gravity, and sampled depth-camera point clouds. A fresh stationary window supplies the IMU constraint for depth-plane fitting. Accepted results contain an up-facing unit normal `n`, a point `p` in mm, and `d = -n dot p` in mm for `n dot x + d = 0`, with frame quality and rejection reasons. Only accepted attempts are saved under `outputs/calibrations` (or the configured resource root).

The camera session is exclusive with recording, photography, and inference. Stop, timeout and disconnection release the camera and clear live values. A saved reference applies to its camera pose; movement requires recalibration. This implementation does not automatically transform skeleton results, track camera translation, or establish absolute measurement accuracy. The diagnostic hardware results are historical evidence; the business workflow needs separate container and physical-camera acceptance.

## Implemented body-mask inference storage

RGBD video and photo inference export depth-aligned K4ABT body-index maps alongside existing keypoint results, using the same model prediction. Each run creates `outputs/masks/<original-resource-name>-masks-<run-id>/`, independently of the keypoint JSON filename. Lossless masks and a versioned index preserve frame/timestamp association, image layout, per-frame tracking-ID mappings, and missing/unavailable states. Keypoint JSON contains no new mask fields. All processed frames are retained under the existing inference frame limit. SDK extraction needs container acceptance; simulated storage and workflow tests do not establish actual mask quality.

Masks also participate in normal resource listing/inspection, complete-folder upload, ZIP download and confirmed group deletion. Upload validates indexed files, decoded sizes, checksums and label mappings before publishing a unique group. Resource metadata exposes source/keypoint paths and completion status for frontend discovery. Deleting a masks group preserves its source and keypoint JSON; hiding and external references remain browser-local. Analysis execution and derived back-surface artifacts are not included in this resource-management step.

The separate Analysis page discovers default resources by filename. Its four-stage photo workflow validates existing masks/keypoints, generates organized depth points, extracts a visible torso/back candidate, applies a frozen floor reference, extracts gravity sections/torso-depth contours, and estimates a spinal surface line from dense depth profiles. Multi-scale curvature and prominence supply candidates; skeletal joints are weak search priors. A continuity-constrained dynamic path and surface reprojection preserve supported segments and mark short interpolation. Insufficient evidence rejects the reference stage while retaining contours and complete diagnostics. Full points, pixel association, mesh, profiles, candidates and quality remain under `outputs/analyses`; previews are independently sampled. Records use v2 only, without rewriting old two-stage runs. Original frame IDs are preserved. No new inference or live camera/IMU session is involved. Video frame selection of 30–60, temporal fusion and asymmetry analysis remain planned. Clothing, occlusion and camera-pose mismatch limit interpretation; synthetic tests do not validate anatomical surface-line accuracy.

## 7. 功能验收要点

完整规划中的单张数据流程验收：RGB 与 RGBD 均可完成输入校验、关键点识别、基础骨架构建、标注展示及结果保存，并能通过独立模块、命令行及单次分析服务调用。三维结果需说明尺度与坐标系，无法估计时明确给出状态和原因。连续输入、轨迹及实时同步等下列能力按后续阶段验收。

- RGB 与 RGBD 两条路径均可独立完成输入、关键点输出、骨架构建和结果保存。
- 在受支持输入上提供三维骨架；对尺度未知、深度无效或估计失败明确标记。
- 连续输入可形成关键点与指标时间序列，丢帧和中断可识别。
- 核心模块可经命令行运行与测试，并可由 FastAPI 调用相同能力。
- 前端能够根据帧和时间信息同步显示画面及识别结果。
- 扩展骨骼与弯曲指标的定义、来源及适用条件可追溯；原型完成情况与医学有效性验证分别评估。
