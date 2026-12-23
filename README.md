# Get started

Implementation of *Joint Resource Allocation and Migration for Multimodal Task Offloading in Rail Transit*

```bash
pip install -r requirements.txt
```

## Dataset 

Download OSDaR23 Dataset and pre-process:

```bash
python main.py data-index        --root D:/datasets/OSDaR23 --out dataset/index.json
python main.py data-cache        --index dataset/index.json --out dataset/cache
python main.py data-lidar-ladder --index dataset/index.json --old dataset/cache --out dataset/cache_ladder
python main.py data-detector train --cache dataset/cache_ladder --fold 0,1,2,3,4 --out dataset/det
python main.py data-detector table --cache dataset/cache_ladder --ckpt dataset/det --out dataset/table
```

## Training and evaluation
```bash
python main.py bandwidth        # convex vs. equal bandwidth split      
python main.py sweeps           # cost vs. lambda, interval, MEC speed  
python main.py online-learning  # online learners vs. best fixed action/IDEAL 

python main.py plot-bandwidth   
python main.py plot-sweeps      
python main.py plot-online-learning
```



