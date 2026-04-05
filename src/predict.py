import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# genre list from original dataset
GENRES = ['Action', 'Adventure', 'Casual', 'Early Access', 'Indie', 
          'Massively Multiplayer', 'RPG', 'Racing', 'Simulation', 
          'Sports', 'Strategy', 'Unknown']

def predict_game(genre, price, discount_pct):
    model = joblib.load('models/gradient_boosting.pkl')
    
    le = LabelEncoder()
    le.fit(GENRES)
    
    genre_encoded = le.transform([genre])[0]
    log_price = np.log1p(price)
    is_free = 1 if price == 0 else 0
    
    features = pd.DataFrame([{
        'genre_encoded': genre_encoded,
        'log_price': log_price,
        'is_free': is_free,
        'Discount_Pct': discount_pct
    }])
    
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1]
    
    return {
        'prediction': 'successful' if prediction == 1 else 'not successful',
        'confidence': f"{probability:.1%}"
    }


if __name__ == "__main__":
    result = predict_game(genre='Indie', price=14.99, discount_pct=0)
    print(result)