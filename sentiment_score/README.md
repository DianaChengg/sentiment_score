conda create -n py39_env python=3.9 -y
conda activate py39_env
python -m pip install --upgrade pip setuptools wheel
python -m pip install jsonpath --no-build-isolation --no-use-pep517
python -m pip install efinance --no-build-isolation --no-use-pep517


pip install -r requirements.txt

