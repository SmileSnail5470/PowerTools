# PowerTools

<p align="center">
  <img src="app/ui/resources/images/logo.png" width="120" alt="PowerTools">
</p>

<h3 align="center">AI 图像与视频处理工具集</h3>

<p align="center">
  水印处理 · 智能消除 · 图像编辑 · 图像修复 · OCR
</p>

<p align="center">
  集成多种 AI 图像与视频处理能力，支持本地模型运行和多种硬件加速。
</p>

<p align="center">
  <a href="https://github.com/SmileSnail5470/PowerTools/releases"><strong>下载最新版本</strong></a>
  · <a href="https://github.com/SmileSnail5470/PowerTools/issues">反馈问题</a>
</p>

## 核心功能

<table>
  <thead>
    <tr>
      <th>分类</th>
      <th>功能</th>
      <th>能力</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3">水印处理</td>
      <td>可见水印移除</td>
      <td>图片、视频水印移除</td>
    </tr>
    <tr>
      <td>可见水印添加</td>
      <td>文字、图片水印</td>
    </tr>
    <tr>
      <td>盲水印</td>
      <td>图片、视频盲水印添加、提取和去除</td>
    </tr>
    <tr>
      <td rowspan="2">图像处理</td>
      <td>智能图像编辑</td>
      <td>提示词驱动的编辑、局部重绘与内容替换</td>
    </tr>
    <tr>
      <td>图像修复</td>
      <td>修复、增强和超分辨率</td>
    </tr>
    <tr>
      <td>文字处理</td>
      <td>OCR</td>
      <td>图片文字识别及导出</td>
    </tr>
    <tr>
      <td>辅助工具</td>
      <td>常用工具箱</td>
      <td>图片拆分、裁剪及结果合成</td>
    </tr>
  </tbody>
</table>

### 效果展示

#### 可见水印移除（图片）

| 原图 | 水印去除结果 |
|---|---|
| <img src="docs/ori/image_with_watermark.webp" width="360" alt="图片水印原图"> | <img src="docs/ori/image_with_watermark.webp" width="360" alt="图片水印去除结果占位"> |

#### 可见水印移除（视频）

| 原视频 | 水印去除结果（占位） |
|---|---|
| <video src="https://raw.githubusercontent.com/SmileSnail5470/PowerTools/feature/docs/ori/video_with_watermark_1.mp4" poster="https://raw.githubusercontent.com/SmileSnail5470/PowerTools/feature/docs/results/video_with_watermark_1_preview.jpg" controls preload="metadata" width="360"></video> | <video src="https://raw.githubusercontent.com/SmileSnail5470/PowerTools/feature/docs/ori/video_with_watermark_1.mp4" poster="https://raw.githubusercontent.com/SmileSnail5470/PowerTools/feature/docs/results/video_with_watermark_1_preview.jpg" controls preload="metadata" width="360"></video> |
| <video src="https://raw.githubusercontent.com/SmileSnail5470/PowerTools/feature/docs/ori/video_with_watermark_2.mp4" poster="https://raw.githubusercontent.com/SmileSnail5470/PowerTools/feature/docs/results/video_with_watermark_2_preview.jpg" controls preload="metadata" width="360"></video> | <video src="https://raw.githubusercontent.com/SmileSnail5470/PowerTools/feature/docs/ori/video_with_watermark_2.mp4" poster="https://raw.githubusercontent.com/SmileSnail5470/PowerTools/feature/docs/results/video_with_watermark_2_preview.jpg" controls preload="metadata" width="360"></video> |

#### 智能图像编辑

| 原图 | 编辑结果 |
|---|---|
| <img src="docs/ori/image_edit.webp" width="360" alt="图像编辑原图"> | <img src="docs/results/image_edit.webp" width="360" alt="图像编辑结果"> |

> 提示词：将蓝色框选区域内佩戴在抬起手腕上的棕色皮表带金属手表整体移除，并以与手臂肤色及明暗过渡一致的皮肤自然延续填补腕部区域；将红色框选区域内男生的蓬松金色头发改为黑色：黑色头发沿原有发丝走向与蓬松质感呈现完整的明暗层次，高光处为带微光泽的深灰色、阴影处为深黑色；将两处绿色框选区域内的衣服——画面左下左臂上的白色短袖袖口与右肩处的白色衣袖部分——换成灰色短袖亚麻睡衣：睡衣面料呈灰色，带有清晰的亚麻织纹与自然褶皱，袖口为宽松的短袖剪裁，边缘贴合无缝痕；蓝色、红色与绿色标注线不得渲染在图像中。

#### 文生图

| 文生图结果 |
|---|
| <img src="docs/ori/kawaii_cat_t2i_out.jpg" width="360" alt="文生图结果：可爱猫咪"> |

> 提示词：A kawaii die-cut sticker of a chubby orange cat, featuring big sparkly eyes and a happy smile with paws raised in greeting and a heart-shaped pink nose. The design should have smooth rounded lines with black outlines and soft gradient shading with pink cheeks.

#### OCR

| 原图 / 检测结果占位 |
|---|
| <img src="docs/ori/ocr.webp" width="360" alt="OCR 原图及检测结果占位"> |

#### 可见水印添加

`【待补充：添加前图片】` → `【待补充：添加后图片】`

#### 盲水印添加、提取与去除

`【待补充：盲水印嵌入效果】` | `【待补充：盲水印提取效果】` | `【待补充：盲水印去除效果】`

#### 图像修复

`【待补充：修复前图片】` → `【待补充：修复后图片】`

#### 常用工具箱

`【待补充：拆分、裁剪及合成结果示例】`

视频修复相关模型的状态以软件界面提示为准。

## 硬件支持

软件启动时会探测硬件、检查组件状态并进行自检，再选择可用后端。

| 后端 | 适用硬件 | 平台 |
|---|---|---|
| CPU | 通用处理器 | Windows / macOS |
| NVIDIA CUDA 12 | 满足软件探测架构与驱动要求的 NVIDIA GPU | Windows x64 |
| NVIDIA CUDA 13 | 满足软件探测架构与驱动要求的较新 NVIDIA GPU | Windows x64 |
| AMD 显卡 | 支持的 AMD / DirectX 12 显卡及部分其他显卡 | Windows x64 |
| Intel 显卡 | 支持的 Intel CPU / GPU / NPU | Windows x64 |


## 安装与使用

1. 在 [GitHub Releases](https://github.com/SmileSnail5470/PowerTools/releases) 或 [夸克网盘](https://pan.quark.cn/s/82baadea041e) 下载对应系统的压缩包。
2. 解压并双击启动 PowerTools 文件；首次运行时按 Windows 或 macOS 的安全提示操作。
3. 进入「教程」页面，查看软件使用教程（可选）。
4. 进入「设置」的「硬件加速」，根据软件自检结果安装配置硬件加速组件。
5. 进入「设置」的「本地 AI 模型」，下载所需 CPU 或 GPU 模型。
6. 从左侧导航选择功能，导入素材并开始处理。

## 授权与许可

| 类型 | 实际规则摘要 |
|---|---|
| Free | 使用随软件配置的免费许可证；部分模型或功能可能受到每日次数限制 |
| Pro | 不受软件内置 Free 功能次数限制；使用上无任何限制 |

具体以软件「授权」页面和实际下发的许可证为准。软件支持按天、月或年选择授权时长；当前购买价格、支付规则和免费试用资格以授权页面为准。

许可证与设备绑定，换机器需要重新申请。软件可自动授权、查询订单或导入 `.lic` 文件激活。

## 反馈

- 提交问题：[GitHub Issues](https://github.com/SmileSnail5470/PowerTools/issues)
- QQ 交流群：`1080076113`
