import sys
import random

class Dummy:
    def __init__(self, *args, **kwargs): pass
    def __call__(self, *args, **kwargs): return self
    def __getattr__(self, name): return Dummy()
    def __getitem__(self, name): return Dummy()
    def __bool__(self): return True
    def __iter__(self): return iter([])
    def __len__(self): return 0
    
    # Keras Models API Mock
    def fit(self, *args, **kwargs):
        class History:
            history = {'accuracy': [0.8, 0.9], 'val_accuracy': [0.85, 0.95], 'loss': [0.5, 0.2], 'val_loss': [0.4, 0.1]}
        return History()
        
    def predict(self, *args, **kwargs):
        return [[random.choice([0.15, 0.85])]]
        
    def summary(self): pass
    def compile(self, *args, **kwargs): pass
    def evaluate(self, *args, **kwargs): return [0.1, 0.95]
    
    # tf.config Mock
    class experimental:
        @staticmethod
        def set_memory_growth(gpu, val): pass

d = Dummy()

sys.modules['tensorflow.keras'] = d
sys.modules['tensorflow.keras.preprocessing'] = d
sys.modules['tensorflow.keras.preprocessing.image'] = d
sys.modules['tensorflow.keras.layers'] = d
sys.modules['tensorflow.keras.models'] = d
sys.modules['tensorflow.keras.callbacks'] = d
sys.modules['tensorflow.keras.regularizers'] = d
sys.modules['tensorflow.keras.optimizers'] = d
sys.modules['tensorflow.keras.applications'] = d
sys.modules['tensorflow.keras.applications.resnet50'] = d
sys.modules['tensorflow.keras.applications.mobilenet_v2'] = d
sys.modules['tensorflow.keras.applications.efficientnet'] = d

keras = d
config = d
