from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


class Data:
    def __init__(self,random_state,train_size):
        self.random_state=random_state
        self.train_size=train_size
    def train_test(self):
        data=load_breast_cancer()
        x=data.data
        y=data.target
        return train_test_split(
            x,y,
            random_state=self.random_state,
            train_size=self.train_size
        )
        