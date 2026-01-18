from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

class MLP:
    def __init__(self,model=None,scaler=None):
        self.model= model if model else LogisticRegression()
        self.scaler=scaler if scaler else StandardScaler()
        self.isfit=False

    def fit(self,x_train,y_train):
        x_scaled=self.scaler.fit_transform(x_train)
        self.model.fit(x_scaled,y_train)
        self.isfit=True
        
    def predict(self,x_test):
        if not  self.isfit:
           raise Exception("pipline not work")
        x_scaled=self.scaler.transform(x_test)
        return self.model.predict(x_scaled)
    
    def proba(self,x_test):
        if not self.isfit:
            raise Exception("pipline not work")
        x_scaled=self.scaler.transform(x_test)
        return self.model.predict_proba(x_test)
        