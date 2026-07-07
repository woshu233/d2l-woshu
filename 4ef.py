import matplotlib.pyplot as plt
import time

plt.ion()

fig, ax = plt.subplots()

for i in range(100):
    ax.cla()
    ax.plot([0, i], [0, i])
    fig.canvas.draw()
    fig.canvas.flush_events()
    plt.pause(0.05)

plt.ioff()
plt.show()