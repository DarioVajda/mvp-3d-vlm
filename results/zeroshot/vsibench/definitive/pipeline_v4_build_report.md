# pipeline_v4 build (upright axes)

- scenes: 287; questions: 5125
- index.csv SHA-256: `a48e7c49011854a67222ec0f7d57b7384945d22ec9769d260ef825583397d2c8`
- relations_v4.json SHA-256: `49d18a74217456d5b2f141d907320c5d3451b2c9c1cd14ab6d9d24e5cac98f1f`
- scales_v4.json SHA-256: `a465c43c4afe2f9d5dd858d8be9e9a2cdc6190a392f861eec2f0b58189b85814`
- digest of every pipeline sheet: `add53d0d85243c53d86ea12b795a38069a5e1db2084e5988ed01e0121c2414b5`
- empty sheets (questions whose sheet has no row): 298
- questions with relations: 1196
- sheet folders no question points to, scaled to metres here: 1711
- scenes without a floor plane (up from the cameras): 6: arkitscenes/42898817, arkitscenes/44358451, scannet/scene0077_01, scannet/scene0207_02, scannet/scene0488_01, scannetpp/e398684d27

| Question type | Questions | With relations |
|---|---:|---:|
| obj_appearance_order | 618 | 0 |
| object_abs_distance | 833 | 507 |
| object_counting | 565 | 0 |
| object_rel_direction_easy | 217 | 110 |
| object_rel_direction_hard | 373 | 184 |
| object_rel_direction_medium | 378 | 197 |
| object_rel_distance | 710 | 198 |
| object_size_estimation | 951 | 0 |
| room_size_estimation | 287 | 0 |
| route_planning | 193 | 0 |

Each scene's scale (metres per reconstruction unit): the median of the three estimates.

| Scene | Priors | Room height | Door height | Median | Floor |
|---|---:|---:|---:|---:|---|
| arkitscenes/41069025 | 3.9062 | 3.2380 | – | 3.5721 | floor |
| arkitscenes/41069043 | 2.1137 | 2.4998 | – | 2.3068 | floor |
| arkitscenes/41069048 | 1.7892 | 1.3142 | 3.1398 | 1.7892 | floor |
| arkitscenes/41125700 | 2.6657 | 4.6437 | – | 3.6547 | floor |
| arkitscenes/41125731 | 2.2810 | 3.1067 | – | 2.6939 | floor |
| arkitscenes/41125760 | 2.2930 (fallback) | 1.8080 | – | 2.0505 | floor |
| arkitscenes/41142280 | 1.5166 | 1.5010 | 2.1709 | 1.5166 | floor |
| arkitscenes/41159504 | 1.8659 | 3.0869 | – | 2.4764 | floor |
| arkitscenes/41159525 | 4.0321 | 4.0978 | – | 4.0650 | floor |
| arkitscenes/41159530 | 2.2930 (fallback) | 1.3211 | – | 1.8071 | floor |
| arkitscenes/41159541 | 3.2972 | 2.6480 | – | 2.9726 | floor |
| arkitscenes/41159555 | 2.0027 | 2.1456 | – | 2.0741 | floor |
| arkitscenes/41159572 | 3.9312 | 2.7136 | – | 3.3224 | floor |
| arkitscenes/41254246 | 3.5173 | 3.5246 | – | 3.5210 | floor |
| arkitscenes/41254386 | 2.0268 | 3.2278 | – | 2.6273 | floor |
| arkitscenes/41254402 | 2.7140 | 3.0775 | – | 2.8957 | floor |
| arkitscenes/41254432 | 4.0952 | 4.3532 | – | 4.2242 | floor |
| arkitscenes/42444950 | 2.7135 | 2.5967 | 5.0787 | 2.7135 | floor |
| arkitscenes/42444954 | 3.1815 | 1.8333 | – | 2.5074 | floor |
| arkitscenes/42444976 | 3.0306 | 3.6800 | – | 3.3553 | floor |
| arkitscenes/42445026 | 3.0193 | 3.0533 | – | 3.0363 | floor |
| arkitscenes/42445031 | 2.9936 | 3.8015 | – | 3.3976 | floor |
| arkitscenes/42445429 | 2.8299 | 3.5377 | – | 3.1838 | floor |
| arkitscenes/42445981 | 3.6928 | 3.7769 | – | 3.7348 | floor |
| arkitscenes/42445984 | 0.6974 | 3.1346 | – | 1.9160 | floor |
| arkitscenes/42446049 | 2.7262 | 2.2404 | – | 2.4833 | floor |
| arkitscenes/42446056 | 4.2834 | 3.3852 | 7.4478 | 4.2834 | floor |
| arkitscenes/42446103 | 4.2699 | 4.8827 | – | 4.5763 | floor |
| arkitscenes/42446116 | 1.8312 | 2.5814 | – | 2.2063 | floor |
| arkitscenes/42446151 | 7.4334 | 4.6231 | – | 6.0283 | floor |
| arkitscenes/42446167 | 3.5249 | 3.2951 | – | 3.4100 | floor |
| arkitscenes/42446517 | 1.9102 | 2.5140 | – | 2.2121 | floor |
| arkitscenes/42446529 | 1.8276 | 2.0403 | – | 1.9340 | floor |
| arkitscenes/42446535 | 0.9709 | 1.4093 | – | 1.1901 | floor |
| arkitscenes/42446541 | 2.7410 | 2.4346 | – | 2.5878 | floor |
| arkitscenes/42897508 | 4.0188 | 1.7726 | 3.0342 | 3.0342 | floor |
| arkitscenes/42897528 | 1.6482 | 1.7092 | – | 1.6787 | floor |
| arkitscenes/42897538 | 2.8619 | 2.9905 | – | 2.9262 | floor |
| arkitscenes/42897554 | 2.8317 | 2.6738 | 2.8066 | 2.8066 | floor |
| arkitscenes/42897564 | 2.3208 | 2.8517 | 3.1264 | 2.8517 | floor |
| arkitscenes/42897629 | 3.0513 | 3.6092 | – | 3.3303 | floor |
| arkitscenes/42897647 | 2.0759 | 2.6205 | – | 2.3482 | floor |
| arkitscenes/42897688 | 5.0957 | 3.4740 | 5.0418 | 5.0418 | floor |
| arkitscenes/42897692 | 2.5307 | 3.5539 | – | 3.0423 | floor |
| arkitscenes/42898486 | 2.9365 | 3.1921 | 3.6567 | 3.1921 | floor |
| arkitscenes/42898527 | 6.4880 | 3.9417 | – | 5.2149 | floor |
| arkitscenes/42898544 | 2.5022 | 2.9126 | – | 2.7074 | floor |
| arkitscenes/42898581 | 4.2631 | 4.2650 | 38.1374 | 4.2650 | floor |
| arkitscenes/42898817 | 2.9720 | 3.4225 | – | 3.1972 | cameras |
| arkitscenes/42898826 | 2.4972 | 3.0981 | – | 2.7976 | floor |
| arkitscenes/42898849 | 2.4612 | 5.1250 | – | 3.7931 | floor |
| arkitscenes/42898869 | 3.8146 | 4.2691 | 4.4027 | 4.2691 | floor |
| arkitscenes/42899461 | 4.4792 | 3.0416 | – | 3.7604 | floor |
| arkitscenes/42899612 | 3.4431 | 4.0491 | – | 3.7461 | floor |
| arkitscenes/42899617 | 3.2223 | 3.1964 | 3.0627 | 3.1964 | floor |
| arkitscenes/42899685 | 3.4236 | 2.7928 | – | 3.1082 | floor |
| arkitscenes/42899696 | 5.6875 | 2.6617 | – | 4.1746 | floor |
| arkitscenes/42899698 | 1.2204 | 1.6320 | – | 1.4262 | floor |
| arkitscenes/42899712 | 4.7744 | 3.7362 | – | 4.2553 | floor |
| arkitscenes/42899720 | 3.7360 | 1.9267 | – | 2.8313 | floor |
| arkitscenes/42899725 | 1.6665 | 1.4492 | 2.6163 | 1.6665 | floor |
| arkitscenes/42899729 | 2.0419 | 1.6285 | – | 1.8352 | floor |
| arkitscenes/42899739 | 1.7198 | 1.7460 | 2.3589 | 1.7460 | floor |
| arkitscenes/44358436 | 3.6248 | 4.4015 | – | 4.0132 | floor |
| arkitscenes/44358442 | 1.7409 | 2.9366 | – | 2.3388 | floor |
| arkitscenes/44358451 | 1.3339 | 2.1440 | – | 1.7389 | cameras |
| arkitscenes/44358499 | 3.9587 | 4.2839 | – | 4.1213 | floor |
| arkitscenes/44358518 | 3.6247 | 3.1678 | – | 3.3962 | floor |
| arkitscenes/44358536 | 2.0528 | 3.1616 | – | 2.6072 | floor |
| arkitscenes/44358582 | 4.7402 | 2.7793 | – | 3.7597 | floor |
| arkitscenes/45260856 | 4.5050 | 4.0694 | 4.9909 | 4.5050 | floor |
| arkitscenes/45260900 | 1.3056 | 2.6623 | – | 1.9840 | floor |
| arkitscenes/45260905 | 4.4021 | 3.1937 | 2.8202 | 3.1937 | floor |
| arkitscenes/45260928 | 4.8304 | 2.8753 | – | 3.8529 | floor |
| arkitscenes/45261121 | 2.9109 | 2.3936 | – | 2.6523 | floor |
| arkitscenes/45261142 | 2.8301 | 3.7271 | – | 3.2786 | floor |
| arkitscenes/45261150 | 2.0937 | 2.3007 | – | 2.1972 | floor |
| arkitscenes/45261182 | 2.5834 | 4.9039 | 3.9540 | 3.9540 | floor |
| arkitscenes/45261575 | 3.4220 | 3.1992 | – | 3.3106 | floor |
| arkitscenes/45261594 | 1.7166 | 2.4458 | – | 2.0812 | floor |
| arkitscenes/45261620 | 2.7540 | 4.2314 | – | 3.4927 | floor |
| arkitscenes/45261637 | 2.6215 | 3.8432 | 3.7096 | 3.7096 | floor |
| arkitscenes/45662924 | 4.8510 | 3.5334 | – | 4.1922 | floor |
| arkitscenes/45662943 | 3.5217 | 3.9623 | – | 3.7420 | floor |
| arkitscenes/45662970 | 2.3556 | 3.0621 | 3.5444 | 3.0621 | floor |
| arkitscenes/45662987 | 4.1330 | 3.2575 | 4.7624 | 4.1330 | floor |
| arkitscenes/45663105 | 2.2930 (fallback) | 2.8788 | – | 2.5859 | floor |
| arkitscenes/45663114 | 2.0031 | 3.3632 | – | 2.6831 | floor |
| arkitscenes/45663154 | 3.5934 | 4.7043 | – | 4.1489 | floor |
| arkitscenes/45663164 | 3.7934 | 4.4211 | 7.6412 | 4.4211 | floor |
| arkitscenes/47115460 | 3.3511 | 3.7622 | 5.8974 | 3.7622 | floor |
| arkitscenes/47115469 | 2.5242 | 2.6433 | 3.2350 | 2.6433 | floor |
| arkitscenes/47115525 | 3.9815 | 3.2171 | 6.2190 | 3.9815 | floor |
| arkitscenes/47115543 | 3.2739 | 2.8426 | – | 3.0583 | floor |
| arkitscenes/47204552 | 3.9737 | 5.8256 | – | 4.8996 | floor |
| arkitscenes/47204566 | 3.6848 | 2.9894 | – | 3.3371 | floor |
| arkitscenes/47204578 | 2.6062 | 4.2702 | – | 3.4382 | floor |
| arkitscenes/47204607 | 2.8878 | 4.1078 | – | 3.4978 | floor |
| arkitscenes/47331063 | 4.0300 | 1.6720 | – | 2.8510 | floor |
| arkitscenes/47331068 | 2.1276 | 1.2900 | – | 1.7088 | floor |
| arkitscenes/47331262 | 2.6084 | 2.4919 | – | 2.5502 | floor |
| arkitscenes/47331316 | 2.8082 | 2.5245 | – | 2.6663 | floor |
| arkitscenes/47331319 | 2.4155 | 2.7298 | – | 2.5727 | floor |
| arkitscenes/47331331 | 1.9313 | 2.2037 | 2.3044 | 2.2037 | floor |
| arkitscenes/47331336 | 1.2315 | 1.3034 | – | 1.2675 | floor |
| arkitscenes/47331644 | 2.7562 | 3.5974 | – | 3.1768 | floor |
| arkitscenes/47331654 | 2.2096 | 4.6207 | – | 3.4151 | floor |
| arkitscenes/47331668 | 3.6332 | 2.5364 | 3.4417 | 3.4417 | floor |
| arkitscenes/47331970 | 4.4218 | 3.1142 | – | 3.7680 | floor |
| arkitscenes/47331972 | 2.6972 | 4.3017 | – | 3.4995 | floor |
| arkitscenes/47331990 | 3.3648 | 2.8857 | 4.1907 | 3.3648 | floor |
| arkitscenes/47332005 | 1.7988 | 4.3615 | – | 3.0801 | floor |
| arkitscenes/47332886 | 3.6704 | 3.3688 | 6.3319 | 3.6704 | floor |
| arkitscenes/47332899 | 3.4257 | 2.5161 | 3.7870 | 3.4257 | floor |
| arkitscenes/47332901 | 4.0493 | 2.0674 | – | 3.0583 | floor |
| arkitscenes/47332908 | 1.7165 | 1.4922 | – | 1.6043 | floor |
| arkitscenes/47332918 | 2.6112 | 4.9349 | – | 3.7730 | floor |
| arkitscenes/47333436 | 2.7700 | 1.9909 | 3.5777 | 2.7700 | floor |
| arkitscenes/47333441 | 2.1953 | 2.0105 | – | 2.1029 | floor |
| arkitscenes/47333457 | 3.1076 | 2.5995 | – | 2.8536 | floor |
| arkitscenes/47333899 | 2.5899 | 2.2380 | – | 2.4140 | floor |
| arkitscenes/47333918 | 14.3127 | 2.2480 | – | 8.2804 | floor |
| arkitscenes/47333924 | 1.3391 | 2.1142 | – | 1.7267 | floor |
| arkitscenes/47333932 | 3.3296 | 2.5814 | 3.4126 | 3.3296 | floor |
| arkitscenes/47333940 | 3.7758 | 3.3378 | – | 3.5568 | floor |
| arkitscenes/47334096 | 2.5192 | 4.4500 | – | 3.4846 | floor |
| arkitscenes/47334103 | 2.5390 | 2.5027 | 3.0132 | 2.5390 | floor |
| arkitscenes/47334107 | 2.5381 | 2.7480 | 3.8937 | 2.7480 | floor |
| arkitscenes/47334117 | 5.1585 | 3.0510 | 6.7364 | 5.1585 | floor |
| arkitscenes/47334238 | 3.2155 | 3.4614 | 4.3162 | 3.4614 | floor |
| arkitscenes/47334239 | 1.5656 | 1.8625 | 3.4573 | 1.8625 | floor |
| arkitscenes/47334254 | 2.2191 | 2.9316 | – | 2.5754 | floor |
| arkitscenes/47334362 | 4.6208 | 3.5712 | 4.5440 | 4.5440 | floor |
| arkitscenes/47334372 | 2.5516 | 1.7786 | 4.2117 | 2.5516 | floor |
| arkitscenes/47334380 | 4.2326 | 2.2900 | – | 3.2613 | floor |
| arkitscenes/47429904 | 2.9791 | 3.1709 | – | 3.0750 | floor |
| arkitscenes/47429912 | 2.1586 | 2.1099 | – | 2.1342 | floor |
| arkitscenes/47429922 | 5.0125 | 2.6223 | 5.9553 | 5.0125 | floor |
| arkitscenes/47429977 | 3.9599 | 2.5285 | – | 3.2442 | floor |
| arkitscenes/47429992 | 2.2930 (fallback) | 2.6397 | – | 2.4663 | floor |
| arkitscenes/47429998 | 3.7656 | 2.2358 | 6.6873 | 3.7656 | floor |
| arkitscenes/47430007 | 3.1693 | 1.4755 | – | 2.3224 | floor |
| arkitscenes/47430023 | 3.3822 | 2.9448 | 5.1907 | 3.3822 | floor |
| arkitscenes/47430034 | 4.7940 | 2.4973 | – | 3.6457 | floor |
| arkitscenes/47430038 | 2.5794 | 1.9050 | – | 2.2422 | floor |
| arkitscenes/47430048 | 1.6043 | 2.2546 | – | 1.9295 | floor |
| arkitscenes/47430422 | 2.1755 | 2.3102 | – | 2.2429 | floor |
| arkitscenes/47430468 | 2.8265 | 4.0853 | – | 3.4559 | floor |
| arkitscenes/47430475 | 1.9559 | 1.6142 | 2.0723 | 1.9559 | floor |
| scannet/scene0025_01 | 1.8664 | 2.5337 | 1.9363 | 1.9363 | floor |
| scannet/scene0030_02 | 2.0553 | 3.4117 | 2.5961 | 2.5961 | floor |
| scannet/scene0046_01 | 1.9120 | 2.4367 | 2.2716 | 2.2716 | floor |
| scannet/scene0050_01 | 3.9190 | 5.9649 | 4.9163 | 4.9163 | floor |
| scannet/scene0077_01 | 2.4458 | 2.4134 | 2.9058 | 2.4458 | cameras |
| scannet/scene0081_02 | 0.8763 | 5.8589 | – | 3.3676 | floor |
| scannet/scene0086_02 | 1.9941 | 3.3405 | 3.8569 | 3.3405 | floor |
| scannet/scene0088_01 | 1.8023 | 3.6632 | 3.0603 | 3.0603 | floor |
| scannet/scene0095_01 | 3.1569 | 4.4770 | – | 3.8169 | floor |
| scannet/scene0100_00 | 1.4617 | 2.4931 | 1.7428 | 1.7428 | floor |
| scannet/scene0144_00 | 1.6385 | 3.1346 | 4.4981 | 3.1346 | floor |
| scannet/scene0146_01 | 2.4792 | 2.6442 | 2.3533 | 2.4792 | floor |
| scannet/scene0149_00 | 2.6125 | 2.5694 | – | 2.5909 | floor |
| scannet/scene0153_00 | 1.8260 | 2.0438 | 2.1694 | 2.0438 | floor |
| scannet/scene0164_02 | 2.1444 | 1.6984 | 2.7545 | 2.1444 | floor |
| scannet/scene0169_01 | 4.0755 | 5.6222 | 8.0202 | 5.6222 | floor |
| scannet/scene0193_01 | 1.5252 | 2.5796 | 1.9226 | 1.9226 | floor |
| scannet/scene0196_00 | 3.4018 | 5.2326 | 5.2811 | 5.2326 | floor |
| scannet/scene0203_01 | 2.2123 | 2.7644 | 3.3389 | 2.7644 | floor |
| scannet/scene0207_02 | 2.4707 | 3.8536 | 3.1127 | 3.1127 | cameras |
| scannet/scene0208_00 | 2.2930 (fallback) | 4.6405 | – | 3.4667 | floor |
| scannet/scene0221_01 | 1.7022 | 4.2322 | 3.2500 | 3.2500 | floor |
| scannet/scene0222_01 | 2.4696 | 4.1918 | 8.4799 | 4.1918 | floor |
| scannet/scene0231_00 | 1.9081 | 3.3216 | 3.4749 | 3.3216 | floor |
| scannet/scene0246_00 | 3.3106 | 4.2994 | – | 3.8050 | floor |
| scannet/scene0251_00 | 4.8192 | 6.0559 | 7.0516 | 6.0559 | floor |
| scannet/scene0277_02 | 1.8453 | 3.1246 | 2.2738 | 2.2738 | floor |
| scannet/scene0304_00 | 2.3120 | 3.7272 | 2.7497 | 2.7497 | floor |
| scannet/scene0307_02 | 2.0425 | 3.2830 | 2.9146 | 2.9146 | floor |
| scannet/scene0316_00 | 2.1790 | 4.4225 | 4.0896 | 4.0896 | floor |
| scannet/scene0328_00 | 2.2751 | 3.1134 | – | 2.6943 | floor |
| scannet/scene0338_00 | 2.5469 | 3.7752 | 3.0259 | 3.0259 | floor |
| scannet/scene0353_00 | 2.4903 | 2.0043 | 3.6523 | 2.4903 | floor |
| scannet/scene0354_00 | 3.3505 | 3.8252 | 3.3929 | 3.3929 | floor |
| scannet/scene0356_00 | 2.2091 | 2.8068 | 2.6246 | 2.6246 | floor |
| scannet/scene0357_01 | 2.7742 | 3.2892 | 3.2960 | 3.2892 | floor |
| scannet/scene0378_01 | 1.4928 | 1.7693 | 1.6414 | 1.6414 | floor |
| scannet/scene0412_00 | 4.2251 | 6.1137 | 5.0197 | 5.0197 | floor |
| scannet/scene0426_00 | 1.6152 | 3.2716 | 2.1420 | 2.1420 | floor |
| scannet/scene0435_02 | 1.5894 | 2.8530 | 2.8964 | 2.8530 | floor |
| scannet/scene0441_00 | 3.4032 | 3.7517 | 4.0667 | 3.7517 | floor |
| scannet/scene0458_00 | 1.8872 | 1.8621 | 1.4986 | 1.8621 | floor |
| scannet/scene0461_00 | 1.8897 | 5.3090 | – | 3.5994 | floor |
| scannet/scene0462_00 | 2.7338 | 2.9188 | 3.0732 | 2.9188 | floor |
| scannet/scene0474_04 | 1.9390 | 2.8866 | 1.9335 | 1.9390 | floor |
| scannet/scene0488_01 | 2.3262 | 3.0748 | – | 2.7005 | cameras |
| scannet/scene0494_00 | 1.8170 | 3.5202 | 2.7260 | 2.7260 | floor |
| scannet/scene0496_00 | 1.9643 | 6.5860 | – | 4.2751 | floor |
| scannet/scene0500_00 | 1.8342 | 5.0929 | 4.6447 | 4.6447 | floor |
| scannet/scene0518_00 | 2.1509 | 3.8302 | – | 2.9906 | floor |
| scannet/scene0550_00 | 1.8503 | 2.0731 | 2.1932 | 2.0731 | floor |
| scannet/scene0553_00 | 1.5382 | 2.2437 | 1.7869 | 1.7869 | floor |
| scannet/scene0565_00 | 4.0888 | 8.3822 | 5.4036 | 5.4036 | floor |
| scannet/scene0568_02 | 2.4887 | 4.6813 | – | 3.5850 | floor |
| scannet/scene0574_01 | 1.6633 | 2.3114 | 1.9317 | 1.9317 | floor |
| scannet/scene0575_01 | 2.3042 | 4.9431 | 3.5910 | 3.5910 | floor |
| scannet/scene0580_01 | 1.7691 | 2.1788 | 2.5688 | 2.1788 | floor |
| scannet/scene0591_01 | 1.9126 | 3.2166 | 2.3434 | 2.3434 | floor |
| scannet/scene0593_00 | 3.4901 | 3.5257 | 5.1702 | 3.5257 | floor |
| scannet/scene0598_02 | 2.2930 (fallback) | 2.9925 | – | 2.6428 | floor |
| scannet/scene0608_00 | 1.1248 | 2.1762 | 2.2395 | 2.1762 | floor |
| scannet/scene0616_01 | 1.6738 | 2.4875 | 2.3697 | 2.3697 | floor |
| scannet/scene0621_00 | 4.0323 | 8.8415 | 6.6908 | 6.6908 | floor |
| scannet/scene0629_01 | 1.5506 | 2.8860 | 2.9500 | 2.8860 | floor |
| scannet/scene0633_00 | 2.5694 | 3.5902 | – | 3.0798 | floor |
| scannet/scene0643_00 | 1.8326 | 2.5822 | 3.6469 | 2.5822 | floor |
| scannet/scene0645_00 | 2.2940 | 3.1175 | 4.3735 | 3.1175 | floor |
| scannet/scene0647_00 | 2.7904 | 4.3271 | 3.5897 | 3.5897 | floor |
| scannet/scene0648_00 | 1.9244 | 1.8769 | – | 1.9007 | floor |
| scannet/scene0651_02 | 1.8032 | 2.4017 | – | 2.1024 | floor |
| scannet/scene0653_00 | 1.7999 | 3.9639 | – | 2.8819 | floor |
| scannet/scene0658_00 | 1.4737 | 2.4675 | – | 1.9706 | floor |
| scannet/scene0663_00 | 1.4065 | 2.4597 | 2.1097 | 2.1097 | floor |
| scannet/scene0664_02 | 1.2613 | 1.4534 | 1.9472 | 1.4534 | floor |
| scannet/scene0665_00 | 2.8620 | 5.8898 | 3.9602 | 3.9602 | floor |
| scannet/scene0671_01 | 0.8539 | 5.8680 | – | 3.3609 | floor |
| scannet/scene0684_01 | 1.9176 | 2.7945 | 2.6124 | 2.6124 | floor |
| scannet/scene0685_00 | 1.6829 | 1.5080 | 1.4558 | 1.5080 | floor |
| scannet/scene0686_00 | 2.2930 (fallback) | 3.1815 | – | 2.7373 | floor |
| scannet/scene0693_00 | 2.3005 | 2.7203 | 2.7383 | 2.7203 | floor |
| scannet/scene0695_00 | 1.6892 | 2.1807 | 1.8150 | 1.8150 | floor |
| scannet/scene0696_01 | 2.4534 | 3.1643 | 3.8866 | 3.1643 | floor |
| scannet/scene0697_01 | 1.5219 | 3.4465 | – | 2.4842 | floor |
| scannet/scene0699_00 | 2.3602 | 5.1207 | 4.4247 | 4.4247 | floor |
| scannet/scene0700_02 | 2.3560 | 4.5271 | 17.0400 | 4.5271 | floor |
| scannet/scene0701_00 | 1.4872 | 6.0158 | – | 3.7515 | floor |
| scannet/scene0702_02 | 2.2339 | 1.7877 | 1.8435 | 1.8435 | floor |
| scannet/scene0704_01 | 2.2930 (fallback) | 4.6947 | – | 3.4939 | floor |
| scannetpp/09c1414f1b | 3.1796 | 3.2716 | – | 3.2256 | floor |
| scannetpp/0d2ee665be | 2.5671 | 3.3757 | 2.8219 | 2.8219 | floor |
| scannetpp/13c3e046d7 | 2.3867 | 2.9285 | 2.7695 | 2.7695 | floor |
| scannetpp/1ada7a0617 | 2.0408 | 2.1534 | 2.1424 | 2.1424 | floor |
| scannetpp/21d970d8de | 2.9753 | 2.8716 | 3.5947 | 2.9753 | floor |
| scannetpp/25f3b7a318 | 2.0576 | 2.6475 | 3.8143 | 2.6475 | floor |
| scannetpp/27dd4da69e | 4.9036 | 4.0719 | 10.0745 | 4.9036 | floor |
| scannetpp/286b55a2bf | 1.3975 | 1.1549 | 1.7398 | 1.3975 | floor |
| scannetpp/31a2c91c43 | 1.2717 | 1.8387 | 1.4282 | 1.4282 | floor |
| scannetpp/3864514494 | 2.1030 | 2.0202 | 2.3237 | 2.1030 | floor |
| scannetpp/38d58a7a31 | 2.2523 | 3.0155 | 3.8487 | 3.0155 | floor |
| scannetpp/3db0a1c8f3 | 6.1849 | 4.4487 | 6.9315 | 6.1849 | floor |
| scannetpp/3e8bba0176 | 1.5911 | 2.2524 | 2.2359 | 2.2359 | floor |
| scannetpp/3f15a9266d | 1.8731 | 2.2303 | 2.5852 | 2.2303 | floor |
| scannetpp/40aec5fffa | 2.2507 | 2.2318 | 1.9586 | 2.2318 | floor |
| scannetpp/45b0dac5e3 | 1.8635 | 2.2307 | 3.2137 | 2.2307 | floor |
| scannetpp/5748ce6f01 | 2.1251 | 2.7240 | 3.0292 | 2.7240 | floor |
| scannetpp/578511c8a9 | 3.4958 | 4.3146 | 5.3950 | 4.3146 | floor |
| scannetpp/5942004064 | 3.2467 | 3.5341 | 3.2779 | 3.2779 | floor |
| scannetpp/5eb31827b7 | 2.3655 | 1.9367 | 3.1407 | 2.3655 | floor |
| scannetpp/5ee7c22ba0 | 1.5510 | 2.0253 | 2.1308 | 2.0253 | floor |
| scannetpp/5f99900f09 | 4.0855 | 3.9134 | 7.3638 | 4.0855 | floor |
| scannetpp/6115eddb86 | 2.4861 | 2.6664 | 2.7881 | 2.6664 | floor |
| scannetpp/7831862f02 | 3.1828 | 4.9839 | 3.7901 | 3.7901 | floor |
| scannetpp/7b6477cb95 | 2.2589 | 2.2520 | 2.2871 | 2.2589 | floor |
| scannetpp/7bc286c1b6 | 1.6881 | 1.6766 | 2.4622 | 1.6881 | floor |
| scannetpp/825d228aec | 2.5541 | 2.0109 | 3.0467 | 2.5541 | floor |
| scannetpp/9071e139d9 | 2.9041 | 4.6056 | 4.0762 | 4.0762 | floor |
| scannetpp/99fa5c25e1 | 2.0663 | 5.0933 | – | 3.5798 | floor |
| scannetpp/a24f64f7fb | 1.4892 | 2.2796 | 7.0515 | 2.2796 | floor |
| scannetpp/a8bf42d646 | 2.5922 | 2.6317 | 3.0798 | 2.6317 | floor |
| scannetpp/a980334473 | 2.2616 | 1.5986 | 2.4813 | 2.2616 | floor |
| scannetpp/ac48a9b736 | 5.5005 | 6.5089 | 7.4218 | 6.5089 | floor |
| scannetpp/acd95847c5 | 1.8872 | 2.5443 | 2.2700 | 2.2700 | floor |
| scannetpp/b0a08200c9 | 1.9686 | 1.7459 | 2.2503 | 1.9686 | floor |
| scannetpp/bcd2436daf | 2.1590 | 3.3841 | – | 2.7716 | floor |
| scannetpp/bde1e479ad | 3.5471 | 3.2866 | 4.5877 | 3.5471 | floor |
| scannetpp/c49a8c6cff | 1.7069 | 2.3144 | 2.2684 | 2.2684 | floor |
| scannetpp/c4c04e6d6c | 3.1915 | 4.8510 | 5.7765 | 4.8510 | floor |
| scannetpp/c50d2d1d42 | 2.6194 | 2.2796 | 2.4158 | 2.4158 | floor |
| scannetpp/c5439f4607 | 3.1038 | 2.6170 | 2.9327 | 2.9327 | floor |
| scannetpp/cc5237fd77 | 1.8223 | 2.2367 | 2.5448 | 2.2367 | floor |
| scannetpp/d755b3d9d8 | 2.6101 | 2.0170 | 2.4798 | 2.4798 | floor |
| scannetpp/e398684d27 | 1.9320 | 1.1539 | 2.0366 | 1.9320 | cameras |
| scannetpp/e7af285f7d | 1.9806 | 2.1939 | 2.3531 | 2.1939 | floor |
| scannetpp/f2dc06b1d2 | 3.4060 | 1.6344 | 2.3561 | 2.3561 | floor |
| scannetpp/f3685d06a9 | 2.3081 | 3.2670 | 3.3003 | 3.2670 | floor |
| scannetpp/f3d64c30f8 | 2.5024 | 3.5899 | 2.9756 | 2.9756 | floor |
| scannetpp/f9f95681fd | 1.9123 | 1.3828 | 2.2878 | 1.9123 | floor |
| scannetpp/fb5a96b1a2 | 1.7328 | 2.7841 | – | 2.2585 | floor |
