import os
import pandas as pd

root = 'data/unlabeled_ct'
ids = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
df = pd.DataFrame({'id': ids, 'label': 0})
df.to_csv('id_label_unlabeled.csv', index=False)
