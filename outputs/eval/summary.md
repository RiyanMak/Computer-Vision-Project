| all | method | clips | init on target | iou | success | recovered | id switches | false pos | fps |
|---|---|---|---|---|---|---|---|---|---|
| all | baseline | 16 | 9/16 | 0.337 | 0.360 | 7/23 | 4 | 280 | 2.48 |
| all | ours | 16 | 9/16 | 0.345 | 0.375 | 7/23 | 6 | 326 | 2.33 |
| all | ours_head | 16 | 9/16 | 0.373 | 0.395 | 8/23 | 7 | 331 | 2.40 |

| source | method | clips | init on target | iou | success | recovered | id switches | false pos | fps |
|---|---|---|---|---|---|---|---|---|---|
| b51 | baseline | 1 | 1/1 | 0.477 | 0.400 | - | 0 | 0 | 1.90 |
| b51 | ours | 1 | 1/1 | 0.477 | 0.400 | - | 0 | 0 | 1.89 |
| b51 | ours_head | 1 | 1/1 | 0.477 | 0.400 | - | 0 | 0 | 1.89 |
| lasot | baseline | 10 | 6/10 | 0.393 | 0.421 | 5/14 | 2 | 172 | 2.68 |
| lasot | ours | 10 | 6/10 | 0.405 | 0.442 | 5/14 | 3 | 206 | 2.65 |
| lasot | ours_head | 10 | 6/10 | 0.405 | 0.442 | 5/14 | 3 | 206 | 2.65 |
| self | baseline | 5 | 2/5 | 0.198 | 0.230 | 2/9 | 2 | 108 | 2.20 |
| self | ours | 5 | 2/5 | 0.198 | 0.238 | 2/9 | 3 | 120 | 1.77 |
| self | ours_head | 5 | 2/5 | 0.287 | 0.300 | 3/9 | 4 | 125 | 1.98 |

| object | method | clips | init on target | iou | success | recovered | id switches | false pos | fps |
|---|---|---|---|---|---|---|---|---|---|
| animal | baseline | 4 | 3/4 | 0.422 | 0.479 | 2/5 | 0 | 41 | 2.72 |
| animal | ours | 4 | 3/4 | 0.452 | 0.530 | 2/5 | 1 | 67 | 2.67 |
| animal | ours_head | 4 | 3/4 | 0.452 | 0.530 | 2/5 | 1 | 67 | 2.67 |
| object | baseline | 7 | 3/7 | 0.230 | 0.225 | 3/12 | 3 | 162 | 2.58 |
| object | ours | 7 | 3/7 | 0.222 | 0.217 | 3/12 | 3 | 174 | 2.36 |
| object | ours_head | 7 | 3/7 | 0.271 | 0.275 | 4/12 | 3 | 158 | 2.47 |
| person | baseline | 5 | 3/5 | 0.420 | 0.454 | 2/6 | 1 | 77 | 2.14 |
| person | ours | 5 | 3/5 | 0.432 | 0.474 | 2/6 | 2 | 85 | 2.01 |
| person | ours_head | 5 | 3/5 | 0.452 | 0.454 | 2/6 | 3 | 106 | 2.08 |

| scene | method | clips | init on target | iou | success | recovered | id switches | false pos | fps |
|---|---|---|---|---|---|---|---|---|---|
| indoor | baseline | 8 | 3/8 | 0.189 | 0.181 | 1/10 | 3 | 227 | 2.43 |
| indoor | ours | 8 | 3/8 | 0.266 | 0.275 | 2/10 | 3 | 235 | 2.21 |
| indoor | ours_head | 8 | 3/8 | 0.310 | 0.326 | 3/10 | 3 | 219 | 2.30 |
| outdoor | baseline | 5 | 3/5 | 0.492 | 0.552 | 4/9 | 0 | 50 | 2.67 |
| outdoor | ours | 5 | 3/5 | 0.405 | 0.463 | 3/9 | 1 | 76 | 2.54 |
| outdoor | ours_head | 5 | 3/5 | 0.425 | 0.443 | 3/9 | 2 | 97 | 2.61 |
| sports | baseline | 3 | 3/3 | 0.475 | 0.517 | 2/4 | 1 | 3 | 2.29 |
| sports | ours | 3 | 3/3 | 0.455 | 0.498 | 2/4 | 2 | 15 | 2.29 |
| sports | ours_head | 3 | 3/3 | 0.455 | 0.498 | 2/4 | 2 | 15 | 2.29 |

| clip | method | init on target | iou | success | recovered | id switches | false pos |
|---|---|---|---|---|---|---|---|
| mouse-1 | baseline | 0 | 0.000 | 0.000 | 0/1 | 0 | 38 |
| mouse-1 | ours | 0 | 0.000 | 0.000 | 0/1 | 0 | 38 |
| mouse-1 | ours_head | 0 | 0.000 | 0.000 | 0/1 | 0 | 38 |
| cup-1 | baseline | 0 | 0.000 | 0.000 | - | 0 | 40 |
| cup-1 | ours | 0 | 0.000 | 0.000 | - | 0 | 40 |
| cup-1 | ours_head | 0 | 0.000 | 0.000 | - | 0 | 40 |
| bottle-18 | baseline | 1 | 0.860 | 0.971 | 2/2 | 0 | 0 |
| bottle-18 | ours | 1 | 0.860 | 0.971 | 2/2 | 0 | 0 |
| bottle-18 | ours_head | 1 | 0.860 | 0.971 | 2/2 | 0 | 0 |
| mouse-8 | baseline | 1 | 0.095 | 0.125 | 0/2 | 0 | 0 |
| mouse-8 | ours | 1 | 0.714 | 0.875 | 1/2 | 0 | 0 |
| mouse-8 | ours_head | 1 | 0.714 | 0.875 | 1/2 | 0 | 0 |
| dog-1 | baseline | 1 | 0.735 | 0.824 | 1/1 | 0 | 0 |
| dog-1 | ours | 1 | 0.815 | 0.912 | 1/1 | 0 | 0 |
| dog-1 | ours_head | 1 | 0.815 | 0.912 | 1/1 | 0 | 0 |
| hat-1 | baseline | 0 | 0.041 | 0.000 | 0/2 | 1 | 27 |
| hat-1 | ours | 0 | 0.041 | 0.000 | 0/2 | 1 | 35 |
| hat-1 | ours_head | 0 | 0.041 | 0.000 | 0/2 | 1 | 35 |
| person-5 | baseline | 1 | 0.934 | 1.000 | 1/1 | 0 | 0 |
| person-5 | ours | 1 | 0.934 | 1.000 | 1/1 | 0 | 0 |
| person-5 | ours_head | 1 | 0.934 | 1.000 | 1/1 | 0 | 0 |
| umbrella-9 | baseline | 1 | 0.412 | 0.325 | - | 1 | 24 |
| umbrella-9 | ours | 1 | 0.412 | 0.325 | - | 1 | 24 |
| umbrella-9 | ours_head | 1 | 0.412 | 0.325 | - | 1 | 24 |
| dog-19 | baseline | 1 | 0.857 | 0.967 | 1/1 | 0 | 3 |
| dog-19 | ours | 1 | 0.278 | 0.333 | 0/1 | 1 | 29 |
| dog-19 | ours_head | 1 | 0.278 | 0.333 | 0/1 | 1 | 29 |
| basketball-14 | baseline | 0 | 0.000 | 0.000 | 0/4 | 0 | 40 |
| basketball-14 | ours | 0 | 0.000 | 0.000 | 0/4 | 0 | 40 |
| basketball-14 | ours_head | 0 | 0.000 | 0.000 | 0/4 | 0 | 40 |
| backpack_and_person | baseline | 0 | 0.010 | 0.000 | 0/1 | 0 | 7 |
| backpack_and_person | ours | 0 | 0.073 | 0.097 | 0/1 | 0 | 7 |
| backpack_and_person | ours_head | 0 | 0.171 | 0.000 | 0/1 | 1 | 28 |
| badminton | baseline | 1 | 0.650 | 0.872 | 1/2 | 0 | 2 |
| badminton | ours | 1 | 0.650 | 0.872 | 1/2 | 1 | 10 |
| badminton | ours_head | 1 | 0.650 | 0.872 | 1/2 | 1 | 10 |
| bottle_water | baseline | 0 | 0.003 | 0.000 | 0/2 | 0 | 30 |
| bottle_water | ours | 0 | 0.003 | 0.000 | 0/2 | 0 | 30 |
| bottle_water | ours_head | 0 | 0.350 | 0.407 | 1/2 | 0 | 14 |
| bro_graduation | baseline | 0 | 0.028 | 0.000 | 0/2 | 1 | 68 |
| bro_graduation | ours | 0 | 0.028 | 0.000 | 0/2 | 1 | 68 |
| bro_graduation | ours_head | 0 | 0.028 | 0.000 | 0/2 | 1 | 68 |
| soccer | baseline | 1 | 0.298 | 0.278 | 1/2 | 1 | 1 |
| soccer | ours | 1 | 0.238 | 0.222 | 1/2 | 1 | 5 |
| soccer | ours_head | 1 | 0.238 | 0.222 | 1/2 | 1 | 5 |
| b51_wizards | baseline | 1 | 0.477 | 0.400 | - | 0 | 0 |
| b51_wizards | ours | 1 | 0.477 | 0.400 | - | 0 | 0 |
| b51_wizards | ours_head | 1 | 0.477 | 0.400 | - | 0 | 0 |
