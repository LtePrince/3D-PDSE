FROM ubuntu:20.04

ARG ACCEPT_EULA=N

# The SDK packages require amd64 and explicit license acceptance.
RUN test "$(dpkg --print-architecture)" = amd64 \
    && test "$ACCEPT_EULA" = Y

ENV TZ=Etc/UTC

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates curl gnupg git tzdata unzip usbutils libegl1 python3 python3-pip \
        build-essential cmake ninja-build nlohmann-json3-dev \
    && curl -fL --retry 3 \
        https://packages.microsoft.com/config/ubuntu/20.04/packages-microsoft-prod.deb \
        -o /tmp/packages-microsoft-prod.deb \
    && dpkg -i /tmp/packages-microsoft-prod.deb \
    && rm /tmp/packages-microsoft-prod.deb \
    && rm -rf /var/lib/apt/lists/*

# Optional HTTP boundary used by VisualPanel; SDK inference remains in subprocesses.
# pip 21.3+ supports PEP 660; pip 25.1+ no longer supports Python 3.8.
RUN python3 -m pip install --no-cache-dir --upgrade 'pip>=21.3,<25.1' \
    && python3 -m pip install --no-cache-dir 'fastapi>=0.115,<0.116' 'uvicorn>=0.30,<0.34' 'pydantic>=2,<3'

COPY docker/azure-kinect.list /etc/apt/sources.list.d/azure-kinect.list
COPY docker/azure-kinect.pref /etc/apt/preferences.d/azure-kinect

# Body Tracking 1.1.2 requires Sensor SDK 1.4.1 exactly.
# Its installer ignores ACCEPT_EULA and checks this exact license hash instead.
RUN apt-get update \
    && printf '%s\n' \
        'libk4abt1.1 libk4abt1.1/accept-eula boolean true' \
        'libk4abt1.1 libk4abt1.1/accepted-eula-hash string 03a13b63730639eeb6626d24fd45cf25131ee8e8e0df3f1b63f552269b176e38' \
        | debconf-set-selections \
    && ACCEPT_EULA=Y DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        libk4a1.4=1.4.1 \
        libk4a1.4-dev=1.4.1 \
        k4a-tools=1.4.1 \
        libk4abt1.1=1.1.2 \
        libk4abt1.1-dev=1.1.2 \
    && apt-mark hold libk4a1.4 libk4a1.4-dev k4a-tools \
        libk4abt1.1 libk4abt1.1-dev \
    && dpkg-query -W -f='${Package}\t${Version}\t${Status}\n' \
        libk4a1.4 libk4a1.4-dev k4a-tools libk4abt1.1 libk4abt1.1-dev \
    && rm -rf /var/lib/apt/lists/*

# Keep the Orbbec implementation separate from the Microsoft SDK libraries.
# These are the exact release assets and runtime packages validated on Femto Bolt.
RUN mkdir -p /opt/orbbec-k4a /opt/orbbec-runtime /tmp/orbbec-downloads \
    && cd /tmp/orbbec-downloads \
    && curl -fL --retry 3 \
        'https://github.com/orbbec/OrbbecSDK-K4A-Wrapper/releases/download/v1.10.5/OrbbecSDK_K4A_Wrapper_v1.10.5_linux_202510221013.zip' \
        -o wrapper.zip \
    && echo '09bd3c77aca3aaab7761fd3c932da592c08bf54d4f62a8803539b9d29c288e7e  wrapper.zip' | sha256sum -c - \
    && curl -fL --retry 3 \
        'https://ppa.launchpadcontent.net/ubuntu-toolchain-r/test/ubuntu/pool/main/g/gcc-16/libgcc-s1_16-20260315-1ubuntu1~20~ppa1_amd64.deb' \
        -o libgcc-s1.deb \
    && echo '00d56c1b9dbd00a8d2abf71fdb495302f19afe9bf6e0fe95e3319cc4e3c103e2  libgcc-s1.deb' | sha256sum -c - \
    && curl -fL --retry 3 \
        'https://ppa.launchpadcontent.net/ubuntu-toolchain-r/test/ubuntu/pool/main/g/gcc-16/libstdc++6_16-20260315-1ubuntu1~20~ppa1_amd64.deb' \
        -o libstdc++6.deb \
    && echo '305438982bacd6fb477574df245c8c6d38b0a424aba9bfdbd21eca9ab560d4fd  libstdc++6.deb' | sha256sum -c - \
    && unzip -q wrapper.zip -d /opt/orbbec-k4a \
    && dpkg-deb -x libgcc-s1.deb /opt/orbbec-runtime \
    && dpkg-deb -x libstdc++6.deb /opt/orbbec-runtime \
    && rm -rf /tmp/orbbec-downloads

COPY docker/orbbec-exec /usr/local/bin/orbbec-exec
RUN chmod 755 /usr/local/bin/orbbec-exec \
    && for library in /opt/orbbec-k4a/bin/k4arecorder /opt/orbbec-k4a/lib/libdepthengine.so; do \
        /usr/local/bin/orbbec-exec ldd "$library" > /tmp/orbbec-ldd.log 2>&1 \
        && cat /tmp/orbbec-ldd.log \
        && ! grep -q 'not found' /tmp/orbbec-ldd.log \
        || { cat /tmp/orbbec-ldd.log; exit 1; }; \
    done \
    && rm /tmp/orbbec-ldd.log

# SKEL uses the container's Python 3.8. The GPU is only needed at runtime.
RUN python3 -m pip install --no-cache-dir 'numpy==1.24.4' 'scipy==1.10.1' \
    && python3 -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu121 \
        'torch==2.4.1+cu121' \
    && python3 -c 'import numpy, scipy.sparse, torch; assert torch.version.cuda == "12.1"; print(numpy.__version__, scipy.__version__, torch.__version__)'

# The offline dual-camera worker detects ChArUco boards without a desktop runtime.
RUN python3 -m pip install --no-cache-dir 'opencv-contrib-python-headless==4.10.0.84' \
    && python3 -c 'import cv2; assert hasattr(cv2.aruco, "CharucoDetector")'

WORKDIR /workspace/3D-PDSE

# The project mount includes the pinned SKEL submodule. Keep weights outside the image.
ENV PYTHONPATH=/workspace/3D-PDSE/src:/workspace/3D-PDSE/third_party/SKEL

EXPOSE 8000

CMD ["bash"]
