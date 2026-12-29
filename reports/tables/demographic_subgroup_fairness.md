| cohort           | method                    | subgroup_axis   | subgroup   |   n_records_mean |   macro_auroc |   macro_auprc |   macro_ece |   macro_abs_citl |   macro_abs_slope_err |
|:-----------------|:--------------------------|:----------------|:-----------|-----------------:|--------------:|--------------:|------------:|-----------------:|----------------------:|
| PTB-XL (test)    | JEPA FT (PTB-XL L0)       | sex             | Male       |           1132   |        0.986  |        0.7982 |      0.0108 |           0.6959 |                0.2635 |
| PTB-XL (test)    | JEPA FT (PTB-XL L0)       | sex             | Female     |           1066   |        0.9864 |        0.8409 |      0.01   |           1.2006 |                0.2111 |
| PTB-XL (test)    | JEPA FT (PTB-XL L0)       | age_band        | 50-69      |            885   |        0.9887 |        0.8375 |      0.0073 |           0.8642 |                0.1502 |
| PTB-XL (test)    | JEPA FT (PTB-XL L0)       | age_band        | <50        |            521   |        0.9611 |        0.8639 |      0.0063 |           1.4762 |                1.9536 |
| PTB-XL (test)    | JEPA FT (PTB-XL L0)       | age_band        | >=70       |            792   |        0.9786 |        0.7732 |      0.0185 |           1.0699 |                0.3205 |
| PTB-XL (test)    | JEPA LP (PTB-XL L0)       | sex             | Male       |           1132   |        0.9858 |        0.8006 |      0.0098 |           0.3976 |                0.1401 |
| PTB-XL (test)    | JEPA LP (PTB-XL L0)       | sex             | Female     |           1066   |        0.9863 |        0.8373 |      0.0084 |           0.3158 |                0.1823 |
| PTB-XL (test)    | JEPA LP (PTB-XL L0)       | age_band        | 50-69      |            885   |        0.9881 |        0.8374 |      0.0084 |           0.5233 |                0.3103 |
| PTB-XL (test)    | JEPA LP (PTB-XL L0)       | age_band        | <50        |            521   |        0.9721 |        0.8698 |      0.0064 |           0.5682 |                2.3657 |
| PTB-XL (test)    | JEPA LP (PTB-XL L0)       | age_band        | >=70       |            792   |        0.9778 |        0.7756 |      0.0153 |           0.1948 |                0.1449 |
| PTB-XL (test)    | XResNet (PTB-XL L0)       | sex             | Male       |           1132   |        0.9824 |        0.776  |      0.0143 |           1.0735 |                0.2434 |
| PTB-XL (test)    | XResNet (PTB-XL L0)       | sex             | Female     |           1066   |        0.984  |        0.8462 |      0.0113 |           0.6542 |                0.2248 |
| PTB-XL (test)    | XResNet (PTB-XL L0)       | age_band        | 50-69      |            885   |        0.9834 |        0.8084 |      0.0101 |           0.9591 |                0.2196 |
| PTB-XL (test)    | XResNet (PTB-XL L0)       | age_band        | <50        |            521   |        0.9584 |        0.848  |      0.0075 |           0.725  |                1.056  |
| PTB-XL (test)    | XResNet (PTB-XL L0)       | age_band        | >=70       |            792   |        0.976  |        0.7802 |      0.0194 |           0.691  |                0.2487 |
| Chapman-Shaoxing | JEPA L0 (N=0)             | age_band        | 50-69      |           2311.2 |        0.9576 |        0.7931 |      0.0807 |           2.6058 |                0.3944 |
| Chapman-Shaoxing | JEPA L0 (N=0)             | age_band        | <50        |           1230.6 |        0.9671 |        0.7239 |      0.0669 |           2.1637 |                0.4117 |
| Chapman-Shaoxing | JEPA L0 (N=0)             | age_band        | >=70       |           1573.2 |        0.9491 |        0.7967 |      0.0557 |           2.4111 |                0.3198 |
| Chapman-Shaoxing | JEPA L0 (N=0)             | sex             | Female     |           2260.8 |        0.9654 |        0.7986 |      0.0597 |           2.257  |                0.3894 |
| Chapman-Shaoxing | JEPA L0 (N=0)             | sex             | Male       |           2854.2 |        0.9481 |        0.7974 |      0.0766 |           2.6044 |                0.3446 |
| Chapman-Shaoxing | JEPA L2 BCTS (N=256)      | age_band        | 50-69      |           2311.2 |        0.9576 |        0.7931 |      0.0237 |           0.5563 |                0.4138 |
| Chapman-Shaoxing | JEPA L2 BCTS (N=256)      | age_band        | <50        |           1230.6 |        0.9671 |        0.7239 |      0.025  |           1.004  |                0.4258 |
| Chapman-Shaoxing | JEPA L2 BCTS (N=256)      | age_band        | >=70       |           1573.2 |        0.9491 |        0.7967 |      0.0295 |           0.7213 |                0.3128 |
| Chapman-Shaoxing | JEPA L2 BCTS (N=256)      | sex             | Female     |           2260.8 |        0.9654 |        0.7986 |      0.0229 |           0.5284 |                0.3875 |
| Chapman-Shaoxing | JEPA L2 BCTS (N=256)      | sex             | Male       |           2854.2 |        0.9481 |        0.7974 |      0.0271 |           0.6087 |                0.3582 |
| Chapman-Shaoxing | JEPA L3 Lin (pool)        | age_band        | 50-69      |           2307.7 |        0.9807 |        0.8581 |      0.0098 |           0.1692 |                0.2373 |
| Chapman-Shaoxing | JEPA L3 Lin (pool)        | age_band        | <50        |           1241.3 |        0.9885 |        0.7727 |      0.0116 |           0.4184 |                0.3657 |
| Chapman-Shaoxing | JEPA L3 Lin (pool)        | age_band        | >=70       |           1566   |        0.9749 |        0.8716 |      0.0099 |           0.2004 |                0.142  |
| Chapman-Shaoxing | JEPA L3 Lin (pool)        | sex             | Female     |           2265.3 |        0.9872 |        0.8718 |      0.0101 |           0.2373 |                0.2686 |
| Chapman-Shaoxing | JEPA L3 Lin (pool)        | sex             | Male       |           2849.7 |        0.9779 |        0.8579 |      0.0094 |           0.1406 |                0.1617 |
| Chapman-Shaoxing | JEPA L4 Arm S (N=1024)    | age_band        | 50-69      |           2311.2 |        0.9692 |        0.8485 |      0.0068 |           0.4387 |                0.1714 |
| Chapman-Shaoxing | JEPA L4 Arm S (N=1024)    | age_band        | <50        |           1230.6 |        0.9751 |        0.7561 |      0.008  |           0.7148 |                0.176  |
| Chapman-Shaoxing | JEPA L4 Arm S (N=1024)    | age_band        | >=70       |           1573.2 |        0.9684 |        0.8509 |      0.0149 |           0.5216 |                0.2276 |
| Chapman-Shaoxing | JEPA L4 Arm S (N=1024)    | sex             | Female     |           2260.8 |        0.9794 |        0.8462 |      0.0079 |           0.5066 |                0.1759 |
| Chapman-Shaoxing | JEPA L4 Arm S (N=1024)    | sex             | Male       |           2854.2 |        0.9662 |        0.8419 |      0.0088 |           0.4117 |                0.1769 |
| Chapman-Shaoxing | JEPA L4 Arm S (pool)      | age_band        | 50-69      |           2307.7 |        0.9929 |        0.8776 |      0.0054 |           0.2232 |                0.1442 |
| Chapman-Shaoxing | JEPA L4 Arm S (pool)      | age_band        | <50        |           1241.3 |        0.9922 |        0.7902 |      0.0065 |           0.6374 |                0.165  |
| Chapman-Shaoxing | JEPA L4 Arm S (pool)      | age_band        | >=70       |           1566   |        0.9881 |        0.9028 |      0.011  |           0.4004 |                0.1932 |
| Chapman-Shaoxing | JEPA L4 Arm S (pool)      | sex             | Female     |           2265.3 |        0.9935 |        0.8937 |      0.0061 |           0.3184 |                0.16   |
| Chapman-Shaoxing | JEPA L4 Arm S (pool)      | sex             | Male       |           2849.7 |        0.9903 |        0.8835 |      0.0068 |           0.287  |                0.1716 |
| Chapman-Shaoxing | JEPA L5 Full FT (pool)    | age_band        | 50-69      |           2307.7 |        0.9919 |        0.8829 |      0.0074 |           0.8091 |                0.394  |
| Chapman-Shaoxing | JEPA L5 Full FT (pool)    | age_band        | <50        |           1241.3 |        0.9869 |        0.8034 |      0.0071 |           1.0831 |                0.3945 |
| Chapman-Shaoxing | JEPA L5 Full FT (pool)    | age_band        | >=70       |           1566   |        0.9875 |        0.9065 |      0.0146 |           0.7566 |                0.4027 |
| Chapman-Shaoxing | JEPA L5 Full FT (pool)    | sex             | Female     |           2265.3 |        0.9936 |        0.8939 |      0.0081 |           0.6529 |                0.3915 |
| Chapman-Shaoxing | JEPA L5 Full FT (pool)    | sex             | Male       |           2849.7 |        0.9886 |        0.8893 |      0.0096 |           0.8403 |                0.4124 |
| Chapman-Shaoxing | XResNet L0 (N=0)          | age_band        | 50-69      |           2311.2 |        0.9678 |        0.8004 |      0.0916 |           3.3504 |                0.2474 |
| Chapman-Shaoxing | XResNet L0 (N=0)          | age_band        | <50        |           1230.6 |        0.9563 |        0.6709 |      0.072  |           2.8043 |                0.3508 |
| Chapman-Shaoxing | XResNet L0 (N=0)          | age_band        | >=70       |           1573.2 |        0.9538 |        0.8163 |      0.0657 |           3.1212 |                0.2108 |
| Chapman-Shaoxing | XResNet L0 (N=0)          | sex             | Female     |           2260.8 |        0.9716 |        0.8113 |      0.0673 |           2.9637 |                0.2599 |
| Chapman-Shaoxing | XResNet L0 (N=0)          | sex             | Male       |           2854.2 |        0.9568 |        0.7991 |      0.0878 |           3.3189 |                0.2361 |
| Chapman-Shaoxing | XResNet L5 Full FT (pool) | age_band        | 50-69      |           2307.7 |        0.9901 |        0.8835 |      0.0075 |           0.3014 |                0.3361 |
| Chapman-Shaoxing | XResNet L5 Full FT (pool) | age_band        | <50        |           1241.3 |        0.9867 |        0.7515 |      0.0079 |           0.8323 |                0.3645 |
| Chapman-Shaoxing | XResNet L5 Full FT (pool) | age_band        | >=70       |           1566   |        0.9845 |        0.9047 |      0.0154 |           0.5207 |                0.3627 |
| Chapman-Shaoxing | XResNet L5 Full FT (pool) | sex             | Female     |           2265.3 |        0.9892 |        0.8933 |      0.0089 |           0.4011 |                0.3401 |
| Chapman-Shaoxing | XResNet L5 Full FT (pool) | sex             | Male       |           2849.7 |        0.988  |        0.8859 |      0.0099 |           0.3584 |                0.3647 |
| G12EC            | JEPA L0 (N=0)             | age_band        | 50-69      |           2346   |        0.9637 |        0.7981 |      0.0379 |           1.8809 |                0.376  |
| G12EC            | JEPA L0 (N=0)             | age_band        | <50        |           1175   |        0.9473 |        0.7068 |      0.0313 |           2.0868 |                0.4105 |
| G12EC            | JEPA L0 (N=0)             | age_band        | >=70       |           1581.6 |        0.9677 |        0.8145 |      0.0503 |           1.779  |                0.3862 |
| G12EC            | JEPA L0 (N=0)             | age_band        | Unknown    |             38.2 |        0.9972 |        0.9735 |      0.0456 |           2.3273 |                4.2846 |
| G12EC            | JEPA L0 (N=0)             | sex             | Female     |           2380.6 |        0.9761 |        0.7952 |      0.0344 |           1.9136 |                0.3697 |
| G12EC            | JEPA L0 (N=0)             | sex             | Male       |           2758.4 |        0.9611 |        0.804  |      0.0445 |           1.8439 |                0.3968 |
| G12EC            | JEPA L2 BCTS (N=256)      | age_band        | 50-69      |           2346   |        0.9637 |        0.7981 |      0.0221 |           0.4338 |                0.3682 |
| G12EC            | JEPA L2 BCTS (N=256)      | age_band        | <50        |           1175   |        0.9473 |        0.7068 |      0.0209 |           0.5613 |                0.4486 |
| G12EC            | JEPA L2 BCTS (N=256)      | age_band        | >=70       |           1581.6 |        0.9677 |        0.8145 |      0.0308 |           0.4838 |                0.3593 |
| G12EC            | JEPA L2 BCTS (N=256)      | age_band        | Unknown    |             38.2 |        0.9972 |        0.9735 |      0.0444 |           0.8557 |                6.9672 |
| G12EC            | JEPA L2 BCTS (N=256)      | sex             | Female     |           2380.6 |        0.9761 |        0.7952 |      0.0219 |           0.5047 |                0.3915 |
| G12EC            | JEPA L2 BCTS (N=256)      | sex             | Male       |           2758.4 |        0.9611 |        0.804  |      0.0244 |           0.457  |                0.3663 |
| G12EC            | JEPA L3 Lin (pool)        | age_band        | 50-69      |           2342   |        0.9708 |        0.8549 |      0.0112 |           0.0994 |                0.1367 |
| G12EC            | JEPA L3 Lin (pool)        | age_band        | <50        |           1169   |        0.971  |        0.8299 |      0.0114 |           0.3216 |                0.3397 |
| G12EC            | JEPA L3 Lin (pool)        | age_band        | >=70       |           1589.3 |        0.9769 |        0.8762 |      0.0166 |           0.168  |                0.1075 |
| G12EC            | JEPA L3 Lin (pool)        | age_band        | Unknown    |             43.5 |        0.9952 |        0.9646 |      0.0311 |           0.9237 |                5.5141 |
| G12EC            | JEPA L3 Lin (pool)        | sex             | Female     |           2381.3 |        0.9828 |        0.8635 |      0.0118 |           0.1758 |                0.1719 |
| G12EC            | JEPA L3 Lin (pool)        | sex             | Male       |           2757.7 |        0.972  |        0.8675 |      0.0111 |           0.1213 |                0.1061 |
| G12EC            | JEPA L4 Arm S (N=1024)    | age_band        | 50-69      |           2346   |        0.9682 |        0.8273 |      0.0111 |           0.2773 |                0.2074 |
| G12EC            | JEPA L4 Arm S (N=1024)    | age_band        | <50        |           1175   |        0.9592 |        0.7634 |      0.0106 |           0.5138 |                0.2035 |
| G12EC            | JEPA L4 Arm S (N=1024)    | age_band        | >=70       |           1581.6 |        0.9715 |        0.8538 |      0.0185 |           0.3631 |                0.2458 |
| G12EC            | JEPA L4 Arm S (N=1024)    | age_band        | Unknown    |             38.2 |        0.995  |        0.9583 |      0.0336 |           1.282  |                4.0953 |
| G12EC            | JEPA L4 Arm S (N=1024)    | sex             | Female     |           2380.6 |        0.9781 |        0.8326 |      0.0107 |           0.3457 |                0.1877 |
| G12EC            | JEPA L4 Arm S (N=1024)    | sex             | Male       |           2758.4 |        0.9668 |        0.8392 |      0.0136 |           0.3117 |                0.2457 |
| G12EC            | JEPA L4 Arm S (pool)      | age_band        | 50-69      |           2342   |        0.9722 |        0.856  |      0.0089 |           0.1828 |                0.1491 |
| G12EC            | JEPA L4 Arm S (pool)      | age_band        | <50        |           1169   |        0.9715 |        0.8447 |      0.0077 |           0.3573 |                0.131  |
| G12EC            | JEPA L4 Arm S (pool)      | age_band        | >=70       |           1589.3 |        0.9776 |        0.889  |      0.0135 |           0.1955 |                0.1596 |
| G12EC            | JEPA L4 Arm S (pool)      | age_band        | Unknown    |             43.5 |        0.9983 |        0.9867 |      0.0199 |           1.4017 |                4.0539 |
| G12EC            | JEPA L4 Arm S (pool)      | sex             | Female     |           2381.3 |        0.9825 |        0.8758 |      0.0077 |           0.1732 |                0.1256 |
| G12EC            | JEPA L4 Arm S (pool)      | sex             | Male       |           2757.7 |        0.9733 |        0.8726 |      0.0101 |           0.1676 |                0.1555 |
| G12EC            | JEPA L5 Full FT (pool)    | age_band        | 50-69      |           2342   |        0.968  |        0.8428 |      0.0153 |           0.5856 |                0.4731 |
| G12EC            | JEPA L5 Full FT (pool)    | age_band        | <50        |           1169   |        0.9632 |        0.8238 |      0.0108 |           0.6859 |                0.3817 |
| G12EC            | JEPA L5 Full FT (pool)    | age_band        | >=70       |           1589.3 |        0.9728 |        0.882  |      0.022  |           0.4201 |                0.4754 |
| G12EC            | JEPA L5 Full FT (pool)    | age_band        | Unknown    |             43.5 |        0.996  |        0.9476 |      0.0158 |           1.8745 |                2.2662 |
| G12EC            | JEPA L5 Full FT (pool)    | sex             | Female     |           2381.3 |        0.9768 |        0.8651 |      0.0132 |           0.366  |                0.4519 |
| G12EC            | JEPA L5 Full FT (pool)    | sex             | Male       |           2757.7 |        0.9683 |        0.8605 |      0.0176 |           0.4938 |                0.4785 |
| G12EC            | XResNet L0 (N=0)          | age_band        | 50-69      |           2346   |        0.9673 |        0.8054 |      0.0432 |           2.1525 |                0.3213 |
| G12EC            | XResNet L0 (N=0)          | age_band        | <50        |           1175   |        0.9548 |        0.739  |      0.0336 |           2.5438 |                0.3349 |
| G12EC            | XResNet L0 (N=0)          | age_band        | >=70       |           1581.6 |        0.9648 |        0.829  |      0.0613 |           2.2469 |                0.3358 |
| G12EC            | XResNet L0 (N=0)          | age_band        | Unknown    |             38.2 |        0.9701 |        0.8719 |      0.0443 |           2.4977 |                1.6749 |
| G12EC            | XResNet L0 (N=0)          | sex             | Female     |           2380.6 |        0.9736 |        0.8055 |      0.0382 |           2.2618 |                0.3166 |
| G12EC            | XResNet L0 (N=0)          | sex             | Male       |           2758.4 |        0.9638 |        0.8151 |      0.0524 |           2.2263 |                0.3424 |
| G12EC            | XResNet L5 Full FT (pool) | age_band        | 50-69      |           2342   |        0.9697 |        0.843  |      0.0128 |           0.295  |                0.2774 |
| G12EC            | XResNet L5 Full FT (pool) | age_band        | <50        |           1169   |        0.9566 |        0.7852 |      0.0095 |           0.3726 |                0.231  |
| G12EC            | XResNet L5 Full FT (pool) | age_band        | >=70       |           1589.3 |        0.9724 |        0.8676 |      0.0171 |           0.3507 |                0.3039 |
| G12EC            | XResNet L5 Full FT (pool) | age_band        | Unknown    |             43.5 |        0.9935 |        0.9256 |      0.0341 |           1.7439 |                2.6362 |
| G12EC            | XResNet L5 Full FT (pool) | sex             | Female     |           2381.3 |        0.9785 |        0.8579 |      0.0102 |           0.2245 |                0.2512 |
| G12EC            | XResNet L5 Full FT (pool) | sex             | Male       |           2757.7 |        0.9683 |        0.8546 |      0.0144 |           0.3216 |                0.3037 |
