from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

class Data:
    def __init__(self,random_state,train_size):
        self.train_size=train_size
        self.random_state=random_state
    def train_data(self):
        data=load_breast_cancer()
        x=data.data
        y=data.target
        return train_test_split(
            x,y,
            train_size=self.train_size,
            random_state=self.random_state
        )

        

