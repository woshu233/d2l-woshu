import torch
from d2l import torch as d2l

def show_heatmaps(matrics, xlabel, ylabel, titles=None, figsize=(2.5,2.5),cmap='Reds'):
    d2l.use_svg_display()
    num_rows, num_cols = matrics.shape[0], matrics.shape[1]
    fig,axes = d2l.plt.subplots(num_rows, num_cols, figsize=figsize,sharex=True, sharey=True,squeeze=False)
    for i, (row_axes, row_matircs) in enumerate(zip(axes, matrics)):
        for j, (ax, matrix) in enumerate(zip(row_axes, row_matircs)):
            pcm = ax.imshow(matrix.detach().numpy(), cmap=cmap)
            if i == num_rows - 1:
                ax.set_xlabel(xlabel)
            if j == 0:
                ax.set_ylabel(ylabel)
            if titles is not None:
                ax.set_title(titles[j])
    fig.colorbar(pcm, ax=axes, shrink=0.6)

attention_weights = torch.eye(100).reshape((1,1,100,100))
show_heatmaps(attention_weights, xlabel='Keys', ylabel='Queries')
d2l.plt.show()