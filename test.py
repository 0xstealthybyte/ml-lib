from Main import MLP


xs = [
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0]
]
ys = [0.0, 1.0, 1.0, 0.0]

brain = MLP(2, [4, 4, 1])


for k in range(100):
    

    ypred = [brain(x) for x in xs]
    

    loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, ypred))
    

    brain.zero_grad()

    loss.backward()

    learning_rate = 0.1
    for p in brain.parameters():
        p.data -= learning_rate * p.grad
        
    print(f"Epoch {k} [+] Total Loss: {loss.data:.5f}")

print("\nFinal Results:")
for x in xs:
    pred = brain(x)
    print(f"Input: {x} [+] Prediction: {pred.data:.4f}")