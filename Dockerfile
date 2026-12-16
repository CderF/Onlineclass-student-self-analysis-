# 在 Linux 容器里无界面运行 pytest（不运行带摄像头和窗口的 main.py）
#
# PyQt5-Qt5、PyQtWebEngine-Qt5、mediapipe 在 Linux 上只有 x86_64 wheel，
# 所以镜像只能是 linux/amd64；Apple Silicon 上由 Docker Desktop 模拟运行，比原生慢。
#
# 构建：docker build --platform linux/amd64 -t cderf/self-analysis-test .
#   平台写在构建命令上，不写死在 FROM 里：镜像清单登记的平台取自构建命令，FROM 写死而命令不写时，
#   Apple Silicon 上构建出的镜像推到 Docker Hub 后会登记成 linux/arm64，x86_64 主机拉不下来。
#   在 Apple Silicon 上漏写 --platform 会在 pip install -r requirements.txt 时失败：
#   PyQt5 没有 arm64 的 wheel，pip 转为从源码编译，因找不到 qmake 报错
# 运行：docker run --rm -v "$PWD/weights:/app/weights:ro" cderf/self-analysis-test
#   权重不进镜像，运行时只读挂载；不挂载时 CameraThread 流程测试会被跳过。
#   追加参数可替换默认命令，例如：... cderf/self-analysis-test python -m pytest tests/test_attention_rules.py
#
# Apple Silicon 上请装 Rosetta（softwareupdate --install-rosetta），并在 Docker Desktop 设置里
# 选 Apple Virtualization framework、打开 "Use Rosetta for x86_64/amd64 emulation"：整套测试约 5 分钟。
# 退回 qemu 模拟时约 23 分钟，几个按固定时限断言的测试（报告页 0.3 秒加载提示、10 秒内页面就绪、
# 录制 1.5 秒内有新样本）会偶发失败；那是模拟太慢，不是代码问题

FROM python:3.10-slim-bookworm

# Qt（offscreen 平台插件）、QtWebEngine（Chromium）与 OpenCV 需要的系统库。
# Linux 上 offscreen 插件要经 X11 的 GLX 建 OpenGL 上下文，否则 QtWebEngine 直接 abort，
# 所以再装虚拟 X 服务器 Xvfb 与 Mesa 软件渲染；tini 作容器的 1 号进程（见文末 ENTRYPOINT）
RUN apt-get update && apt-get install -y --no-install-recommends \
        tini xvfb xauth libgl1-mesa-dri \
        libgl1 libegl1 libglib2.0-0 libfontconfig1 libfreetype6 libdbus-1-3 \
        libxkbcommon0 libx11-6 libx11-xcb1 libxcb1 libxext6 libxrender1 libxi6 \
        libxcomposite1 libxdamage1 libxrandr2 libxtst6 libxkbfile1 libxshmfence1 \
        libnss3 libasound2 libgbm1 libdrm2 libexpat1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    QT_QPA_PLATFORM=offscreen \
    QTWEBENGINE_DISABLE_SANDBOX=1 \
    QTWEBENGINE_CHROMIUM_FLAGS=--disable-gpu \
    LIBGL_ALWAYS_SOFTWARE=1 \
    GALLIUM_DRIVER=softpipe
# softpipe：Mesa 默认的 llvmpipe 要 LLVM 即时编译，在 qemu 的 x86_64 模拟下会报错 abort

WORKDIR /app

# 先单独装 CPU 版 torch：PyPI 上 x86_64 的 torch 会连带数 GB 的 CUDA 依赖。
# torch 的其他依赖仍从 PyPI 取；基础镜像自带的 pip 太旧，读不了 PyTorch 源的部分包，先升级
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple \
        torch==2.10.0+cpu torchvision==0.25.0+cpu

# 只复制依赖清单再安装：代码改动时这一层可直接用缓存，不必重装依赖
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# ENTRYPOINT 固定在 Xvfb 里运行；CMD 是默认命令，docker run 时追加的参数只替换 CMD。
# xvfb-run 当 1 号进程时收不到 Xvfb 就绪的 SIGUSR1，会永远等下去；由 tini 当 1 号进程，
# 它还负责回收 QtWebEngine 的子进程、转发 Ctrl-C
ENTRYPOINT ["tini", "--", "xvfb-run", "-a"]
CMD ["python", "-m", "pytest"]
