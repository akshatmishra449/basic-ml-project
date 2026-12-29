from sklearn.linear_model import LogisticRegression

x = [[10], [20], [30], [80]]
y = [0, 0, 1, 1]

model = LogisticRegression()
model.fit(x, y)

print(model.predict([[50]]))
