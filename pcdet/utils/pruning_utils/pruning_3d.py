import torch
import torch.nn.functional as F
import numpy as np
from copy import deepcopy


def pruning(structure, fea, eta = 0.5, mode = 'norm'):

    block_num = len(structure)
    print(block_num)

    structure_a = deepcopy(structure)
    structure_b = deepcopy(structure)
    structure_c = deepcopy(structure)
    structure_d = deepcopy(structure)

    for i_block in range(block_num):

        # conv size
        c_o, z, x, y, c_i = structure[i_block][0].weight.shape
        print(structure[i_block][0].weight.shape)

        pruned_num = np.int(c_o * eta)

        a = torch.zeros(c_o)
        b = torch.zeros(c_o)
        c = torch.zeros(c_o)
        d = torch.zeros(c_o)

        for i_out in range(c_o):
            a[i_out] = structure[i_block][0].weight[i_out, :, :, :, :].abs().sum()

            b_tmp = structure[i_block][0].weight[i_out, :, :, :, :].abs().sum(dim=(1, 2)).max(dim=0)
            # print(b_tmp[0].shape)
            b[i_out] = b_tmp[0].sum()

            c_tmp = structure[i_block][0].weight[i_out, :, :, :, :].abs().sum(dim=(0, 1)).max(dim=0)
            # print(c_tmp[0].shape)
            c[i_out] = c_tmp[0].sum()

            d_tmp = structure[i_block][0].weight[i_out, :, :, :, :].abs().sum(dim=(0, 2)).max(dim=0)
            # print(d_tmp[0].shape)
            d[i_out] = d_tmp[0].sum()

        _, idx_a = a.sort()
        _, idx_b = b.sort()
        _, idx_c = c.sort()
        _, idx_d = d.sort()

        with torch.no_grad():
            fea_post_before = structure(fea)

        with torch.no_grad():
            # structure_a = deepcopy(structure)
            # structure_b = deepcopy(structure)
            # structure_c = deepcopy(structure)
            # structure_d = deepcopy(structure)

            for j in range(pruned_num):
                structure_a[i_block][0].weight[idx_a[j]] = 0
                structure_b[i_block][0].weight[idx_b[j]] = 0
                structure_c[i_block][0].weight[idx_c[j]] = 0
                structure_d[i_block][0].weight[idx_d[j]] = 0

            if mode == 'norm':
                fea_post_post = structure(fea)
                error = torch.norm((fea_post_before.dense() - fea_post_post.dense()), p=1)
                print('*' * 20)
                print('1', error)
                print('*' * 20)

                fea_post_post = structure_a(fea)
                error = torch.norm((fea_post_before.dense() - fea_post_post.dense()), p=1)
                print('*' * 20)
                print('2', error)
                print('*' * 20)

                fea_post_post = structure_b(fea)
                error = torch.norm((fea_post_before.dense() - fea_post_post.dense()), p=1)
                print('*' * 20)
                print('3', error)
                print('*' * 20)

                fea_post_post = structure_c(fea)
                error = torch.norm((fea_post_before.dense() - fea_post_post.dense()), p=1)
                print('*' * 20)
                print('4', error)
                print('*' * 20)

                fea_post_post = structure_d(fea)
                error = torch.norm((fea_post_before.dense() - fea_post_post.dense()), p=1)
                print('*' * 20)
                print('5', error)
                print('*' * 20)

            elif mode == 'mse':

                fea_post_post = structure(fea)
                error = F.mse_loss(fea_post_before.features.contiguous(), fea_post_post.features.contiguous())
                print('*' * 20)
                print('1', error)
                print('*' * 20)

                fea_post_post = structure_a(fea)
                error = F.mse_loss(fea_post_before.features.contiguous(), fea_post_post.features.contiguous())
                print('*' * 20)
                print('2', error)
                print('*' * 20)

                fea_post_post = structure_b(fea)
                error = F.mse_loss(fea_post_before.features.contiguous(), fea_post_post.features.contiguous())
                print('*' * 20)
                print('3', error)
                print('*' * 20)

                fea_post_post = structure_c(fea)
                error = F.mse_loss(fea_post_before.features.contiguous(), fea_post_post.features.contiguous())
                print('*' * 20)
                print('4', error)
                print('*' * 20)

                fea_post_post = structure_d(fea)
                error = F.mse_loss(fea_post_before.features.contiguous(), fea_post_post.features.contiguous())
                print('*' * 20)
                print('5', error)
                print('*' * 20)


    assert False
'''


    # print(structure[0][0].weight.shape)
    # print(fea.features.contiguous().shape)

    pruned_num = np.int(structure[0][0].weight.shape[0]*eta)

    # print(structure[0][0].weight.shape)
    a = torch.zeros(structure[0][0].weight.shape[0])
    b = torch.zeros(structure[0][0].weight.shape[0])
    c = torch.zeros(structure[0][0].weight.shape[0])
    d = torch.zeros(structure[0][0].weight.shape[0])

    for i in range(structure[0][0].weight.shape[0]):
        a[i] = structure[0][0].weight[i,:,:,:,:].abs().sum()

        b_tmp = structure[0][0].weight[i, :, :, :, :].abs().sum(dim=(1,2)).max(dim=0)
        b[i] = b_tmp[0].sum()
        # print(b_tmp[0].shape)

        c_tmp = structure[0][0].weight[i, :, :, :, :].abs().sum(dim=(0,1)).max(dim=0)
        c[i] = c_tmp[0].sum()
        # print(c_tmp[0].shape)

        d_tmp = structure[0][0].weight[i, :, :, :, :].abs().sum(dim=(0,2)).max(dim=0)
        d[i] = d_tmp[0].sum()
        # print(d_tmp[0].shape)

    _, idx_a = a.sort()
    _, idx_b = b.sort()
    _, idx_c = c.sort()
    _, idx_d = d.sort()


    with torch.no_grad():
        fea_post_before = structure(fea)


    with torch.no_grad():
        structure_a = deepcopy(structure)
        structure_b = deepcopy(structure)
        structure_c = deepcopy(structure)
        structure_d = deepcopy(structure)

        for j in range(pruned_num):
            structure_a[0][0].weight[idx_a[j]] = 0
            structure_b[0][0].weight[idx_b[j]] = 0
            structure_c[0][0].weight[idx_c[j]] = 0
            structure_d[0][0].weight[idx_d[j]] = 0

        if mode == 'norm':
            fea_post_post = structure(fea)
            error = torch.norm((fea_post_before.dense()-fea_post_post.dense()), p=1)
            print('*'*20)
            print('1', error)
            print('*' * 20)

            fea_post_post = structure_a(fea)
            error =torch.norm((fea_post_before.dense()-fea_post_post.dense()), p=1)
            print('*' * 20)
            print('2',error)
            print('*' * 20)

            fea_post_post = structure_b(fea)
            error = torch.norm((fea_post_before.dense()-fea_post_post.dense()), p=1)
            print('*' * 20)
            print('3',error)
            print('*' * 20)

            fea_post_post = structure_c(fea)
            error = torch.norm((fea_post_before.dense()-fea_post_post.dense()), p=1)
            print('*' * 20)
            print('4',error)
            print('*' * 20)

            fea_post_post = structure_d(fea)
            error = torch.norm((fea_post_before.dense()-fea_post_post.dense()), p=1)
            print('*' * 20)
            print('5',error)
            print('*' * 20)

        elif mode == 'mse':

            fea_post_post = structure(fea)
            error = F.mse_loss(fea_post_before.features.contiguous(), fea_post_post.features.contiguous())
            print('*' * 20)
            print('1', error)
            print('*' * 20)

            fea_post_post = structure_a(fea)
            error = F.mse_loss(fea_post_before.features.contiguous(), fea_post_post.features.contiguous())
            print('*' * 20)
            print('2', error)
            print('*' * 20)

            fea_post_post = structure_b(fea)
            error = F.mse_loss(fea_post_before.features.contiguous(), fea_post_post.features.contiguous())
            print('*' * 20)
            print('3', error)
            print('*' * 20)

            fea_post_post = structure_c(fea)
            error = F.mse_loss(fea_post_before.features.contiguous(), fea_post_post.features.contiguous())
            print('*' * 20)
            print('4', error)
            print('*' * 20)

            fea_post_post = structure_d(fea)
            error = F.mse_loss(fea_post_before.features.contiguous(), fea_post_post.features.contiguous())
            print('*' * 20)
            print('5', error)
            print('*' * 20)

    assert False
'''


