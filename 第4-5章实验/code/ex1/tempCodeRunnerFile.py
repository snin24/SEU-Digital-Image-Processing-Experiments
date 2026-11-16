# 每列均值
plt.subplot(1, 2, 1)
plt.plot(col_mean)
plt.title("Column Mean")
plt.xlabel("Column Index")
plt.ylabel("Mean Intensity")
plt.grid()

# 每行均值
plt.subplot(1, 2, 2)
plt.plot(row_mean)
plt.title("Row Mean")
plt.xlabel("Row Index")
plt.ylabel("Mean Intensity")
plt.grid()

plt.tight_layout()
plt.show()