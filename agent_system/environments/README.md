# Environment Setup

The main SPID release keeps two text-agent environments in the active tree: ALFWorld and WebShop. Other exploratory environments were archived under `legacy/`.

## ALFWorld

```bash
pip install gymnasium==0.29.1 stable-baselines3==2.6.0 alfworld
alfworld-download -f
```

The run scripts set `ALFWORLD_DATA=data/alfworld` and call:

```bash
python -m examples.data_preprocess.prepare --mode text --local_dir data/alfworld
```

## WebShop

WebShop generally expects Python 3.10.

```bash
conda create -n spid-webshop python=3.10 -y
conda activate spid-webshop
cd agent_system/environments/env_package/webshop/webshop
./setup.sh -d all
cd -
pip install -e .
```

If `gdown` cannot fetch Google Drive files automatically, follow the WebShop setup prompt and provide the needed cookie or download the data manually.

Verify the local WebShop install:

```bash
cd agent_system/environments/env_package/webshop/webshop
python run_web_agent_text_env.py
```
