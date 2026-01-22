from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

class mlp:
    def __init__(self,model=None,scaler=None):
        self.model= model if model else LogisticRegression()
        self.scaler=  scaler if scaler else StandardScaler()
        self.isfite=False

    def preprocessing(self,x_train,y_train):
        x_scaled=self.scaler.fit_transform(x_train)
        self.model.fit(x_scaled,y_train)
        self.isfite=True

    def predict(self,x_test):
        if not self.isfite:
            raise Exception("pipeline did not fit")
        else:
            x_scaled=self.scaler.transform(x_test)
            return self.model.predict(x_scaled)
    
    def predict_proba(self,x_test):
        if not self.isfite:
            raise Exception("pipeline did not fit")
        else:
            x_scaled=self.scaler.transform(x_test)
            return self.model.predict_proba(x_scaled)
        