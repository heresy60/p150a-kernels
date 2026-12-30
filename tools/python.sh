# The Python for the scripts (PY). Set P150A_PYTHON to the Python of the environment that has kohakutt.
PY=${P150A_PYTHON:-$([ -x ~/ktt/bin/python ] && echo ~/ktt/bin/python || command -v python3)}
# The site-packages folder with the wheels of Kohaku-TT and torch. Set KTT_SITE to use another one.
site() { echo "${KTT_SITE:-$($PY -c 'import sysconfig; print(sysconfig.get_path("platlib"))')}"; }
