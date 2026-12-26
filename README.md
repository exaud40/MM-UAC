*Joint Resource Allocation and Migration for Multimodal Task Offloading in Rail Transit*

## Get started
```bash
pip install -r requirements.txt
```

## Dataset

Download  ([OSDaR23 dataset](https://data.fid-move.de/dataset/osdar23), 
sensor data CC BY-SA 3.0 de, annotations CC0), extract the archives, and build the accuracy table.

```bash
python main.py data-index        --root D:\Datasets\HSR\OSDaR23 --out dataset/index.json
python main.py data-cache        --index dataset/index.json --out dataset/cache
python main.py data-lidar-ladder --index dataset/index.json --old dataset/cache --out dataset/cache_ladder
python main.py data-detector train --cache dataset/cache_ladder --fold 0,1,2,3,4 --out dataset/det
python main.py data-detector table --cache dataset/cache_ladder --ckpt dataset/det --out dataset/table
```

## Train and evaluation

Paths and all settings are in `config.py`.

```bash
python main.py bandwidth        
python main.py sweeps           
python main.py online-learning  

python main.py plot-bandwidth   
python main.py plot-sweeps     
python main.py plot-online-learning
```





