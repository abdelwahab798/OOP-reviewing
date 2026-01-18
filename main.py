from data import Data
from pipeline import mlp
from sklearn.metrics import accuracy_score,classification_report
loader=Data(train_size=0.2,random_state=42)
x_train,x_test,y_trian,y_test=loader.train_data()
pipe=mlp()
pipe.fit(x_train,y_trian)
y_pred = pipe.predict(x_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
