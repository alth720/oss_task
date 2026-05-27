from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn import metrics

# 1. 와인 데이터셋 로드 
wine = datasets.load_wine()
print(wine)

# 2. 훈련 데이터와 테스트 데이터 분리 
X = wine.data
y = wine.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.4,
    random_state=4
)   # (80:20)으로 분할 

print("훈련 데이터 크기 :", X_train.shape)
print("테스트 데이터 크기 :", X_test.shape)

# 3. 머신러닝 모델 생성 및 학습
knn = KNeighborsClassifier(n_neighbors=7)
knn.fit(X_train, y_train)

# 4. 예측 수행
y_pred = knn.predict(X_test)

# 5. 정확도 출력
scores = metrics.accuracy_score(y_test, y_pred)

print("정확도 :", scores)
