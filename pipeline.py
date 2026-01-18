from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

class mlp:
    def __init__(self,model=None,scaler=None):
        self.scaler=scaler if scaler else StandardScaler()
        self.model=model if model else LogisticRegression()
        self.is_fitied=False


    def fit(self,x_train,y_train):
        x_scaled=self.scaler.fit_transform(x_train)
        self.model.fit(x_scaled,y_train)
        self.is_fitied=True

    def predict(self,x_test):
        if not self.is_fitied:
            raise Exception("pipeline did not fit")
        else:
            x_scaled=self.scaler.fit_transform(x_test)
            return self.model.predict(x_test)
    def proba(self,x_test):
        if not self.is_fitied:
            raise Exception("pipeline did not fit")
        else:
            x_scaled=self.scaler.fit_transform(x_test)
            return self.model.predict_proba(x_test)
        