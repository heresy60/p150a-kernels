# The Python for the scripts (PY). Set P150A_PYTHON to the Python of the environment that has kohakutt.
PY=${P150A_PYTHON:-$([ -x ~/ktt/bin/python ] && echo ~/ktt/bin/python || command -v python3)}
