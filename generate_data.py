
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


time = np.arange(0, 1000, 1)  


normal_traffic = np.sin(time / 50.0) * 10 + 50 + np.random.normal(0, 1, len(time))


traffic_with_attack = normal_traffic.copy()
attack_start = 700
attack_duration = 50
attack_magnitude = 50  
traffic_with_attack[attack_start:attack_start+attack_duration] += (
    np.random.normal(attack_magnitude, 10, attack_duration)
)


df = pd.DataFrame({
    "time": time,
    "traffic": traffic_with_attack
})
df.to_csv("traffic_data.csv", index=False)
print("Saved traffic_data.csv (1000 rows)")


plt.figure(figsize=(10, 4))
plt.plot(time, traffic_with_attack, label="traffic (with injected attack)")
plt.axvspan(attack_start, attack_start + attack_duration, color="red", alpha=0.12, label="injected attack")
plt.xlabel("time (seconds)")
plt.ylabel("packets per second (simulated)")
plt.title("Simulated Network Traffic (normal + injected DDoS spike)")
plt.legend()
plt.tight_layout()
plt.show()
