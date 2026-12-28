from .raw_stream import load_all,store


if __name__=='__main__':
    data = load_all()
    from .seal import predict
    predictions = predict(data)
    from .score import evaluate
    store('results.json',evaluate(predictions))
    print('Complete')
