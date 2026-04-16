import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# set seed for reproducibility
np.random.seed(42)

# number of records
num_records = 1000

# generate random timestamps
start_date = datetime(2024, 1, 1)

timestamps = [
    start_date + timedelta(minutes=random.randint(0, 60*24*30))
    for _ in range(num_records)
]

# locations in Delhi NCR
locations = ["Delhi", "Noida", "Gurgaon", "Ghaziabad", "Faridabad"]

data = {
    "ride_id": range(1, num_records + 1),
    "timestamp": timestamps,
    "pickup_location": np.random.choice(locations, num_records),
    "drop_location": np.random.choice(locations, num_records),
    "ride_distance_km": np.random.randint(1, 25, num_records),
    "fare_amount": np.random.randint(50, 500, num_records)
}

df = pd.DataFrame(data)

df.to_csv("uber_ride_data.csv", index=False)

print("Dataset created successfully!")
print(df.head())