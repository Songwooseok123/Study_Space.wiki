```
import os 
import pickle
os.makedirs('result', exist_ok=True) # exist_ok = True : 폴더가 없으면 생성하고, 이미 존재하면 무시합니다.
with open('result'+"/responses_before_train.pkl","wb") as f:
    pickle.dump(responses, f)
```

불러오기
```
import pickle

with open('result'+"/responses_before_train.pkl","rb") as f:
    list_ex_load = pickle.load(f)
```
