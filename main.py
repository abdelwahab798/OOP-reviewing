from data import Data
from pipeline import MLP
from sklearn.metrics import accuracy_score,classification_report

loader=Data(random_state=42,train_size=0.2)
x_train,x_test,y_trian,y_test=loader.load()
piple=MLP()
piple.fit(x_train,y_trian)
y_pred=piple.predict(x_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))