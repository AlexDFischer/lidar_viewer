"""Depth colormaps ported from AlexDFischer/sinkholes."""
import base64
import math
import numpy as np

_TABLES = {
    'rainbow_4_reverse': (
        '1gUN2AcN2goN3A0N3g8N4BEN4hMN5BUN5hcN6BkN6RsN6xwN7R4N7yAN8SIN8yQN9CYM9ikM9ysM+S4M'
        '+jEM+zQN/DgN/DsN/T8N/UIN/kYN/koN/k0N/lEO/lQO/lgO/lsP/l4P/mEP/mQP/mcQ/WoQ/W0R/XAR'
        '/XMR/XUS/XgS/XsS/H0T/IAT/IMU/IUU/IcU/IoV+4wV+48V+5EV+5MV+5YV+5gV+5oV+5wV+54V+6AU'
        '+6MU+6UU+6cT+6kT+6sT+60S+68S+7ES+7MR+7UR+7cQ+7kQ+7wP+74P+8AO+8IO+8QN+8YN+sgM+soL'
        '+swL+s4K+tAJ+dII+dMI+dUH+NcG99kF9toF9dsE9NwD8t0D8N4C7t4C7N4C6d4B5t4B5N4B4d0B3twB'
        '29wB2NsB1doB0tkBz9gBzNcBydYCxtUCw9QCwNMCvtICu9ECuNACtc8Css4Cr80Dq8wDqMsDpcoDoskD'
        'n8gDnMcDmcYDlsUDk8QEkMMEjcIEicEEhsAEg78EgL4EfL0EebwFdrsFcroFb7kFa7gFaLcFZLYFYbUG'
        'XbQGWbMGVbIHUbEITq8JSq4LRq0OQqwRP6sUO6oYOagdNqciNKUnMqQsMaIyMaE3MJ89MJ5DL5xJL5pP'
        'L5hVLpdcLZViK5NoKZFuJ5BzJI55IIx/HYqFGYiKFIeQEIWVC4OaB4CfBX6kBXypBnquCXezDXW3EHK8'
        'FHDAF23FGWrJG2fNHWTSHmHWH17aH1veH1jhHlXlHlLoHU/qG0zsGkruGUfvF0XvFkLwFUDvFD7uEzzt'
        'EjvsEjnrEjjpETbnETXlETPjEDLiEDDgEC/eEC3cDyzaDyvYDynWDijUDibSDiXQDSPODSLMDSDKDB7I'
        'DB3GDBvECxnDCxjBCha/ChS9CRK7CRC5CA+3CA21BwuzBwmxBgeuBgWsBgSqBQOnBQKkBQGiBQGfBQCc'
        'BACZBACWBACTBACQBACNBACKBACHBACEBACBBAB+BAB7BAB4BAB1AwByAwBvAwBs'
    ),
    'gist_rainbow': (
        '/wAp/wAj/wAe/wAZ/wAT/wAO/wAJ/wAD/wIA/wcA/w0A/xIA/xgA/x0A/yIA/ygA/y0A/zMA/zgA/z0A'
        '/0MA/0gA/04A/1MA/1gA/14A/2MA/2kA/24A/3MA/3kA/34A/4QA/4kA/44A/5QA/5kA/58A/6QA/6kA'
        '/68A/7QA/7oA/78A/8QA/8oA/88A/9UA/9oA/+AA/+UA/+oA//AA//UA//sA/v8A+f8A8/8A7v8A6P8A'
        '4/8A3v8A2P8A0/8Azf8AyP8Aw/8Avf8AuP8Asv8Arf8AqP8Aov8Anf8Al/8Akv8Ajf8Ah/8Agv8AfP8A'
        'd/8Acv8AbP8AZ/8AYf8AXP8AVv8AUf8ATP8ARv8AQf8AO/8ANv8AMf8AK/8AJv8AIP8AG/8AFv8AEP8A'
        'C/8ABf8AAP8AAP8FAP8LAP8QAP8WAP8bAP8gAP8mAP8rAP8wAP82AP87AP9BAP9GAP9LAP9RAP9WAP9b'
        'AP9hAP9mAP9sAP9xAP92AP98AP+BAP+GAP+MAP+RAP+XAP+cAP+hAP+nAP+sAP+xAP+3AP+8AP/CAP/H'
        'AP/MAP/SAP/XAP/cAP/iAP/nAP/tAP/yAP/3AP/9APz/APb/APH/AOz/AOb/AOH/ANv/ANb/AND/AMv/'
        'AMb/AMD/ALv/ALX/ALD/AKr/AKX/AKD/AJr/AJX/AI//AIr/AIT/AH//AHn/AHT/AG//AGn/AGT/AF7/'
        'AFn/AFP/AE7/AEn/AEP/AD7/ADj/ADP/AC3/ACj/ACP/AB3/ABj/ABL/AA3/AAf/AAL/BAD/CQD/DgD/'
        'FAD/GQD/HwD/JAD/KgD/LwD/NAD/OgD/PwD/RQD/SgD/UAD/VQD/WgD/YAD/ZQD/awD/cAD/dgD/ewD/'
        'gQD/hgD/iwD/kQD/lgD/nAD/oQD/pwD/rAD/sQD/twD/vAD/wgD/xwD/zQD/0gD/1wD/3QD/4gD/6AD/'
        '7QD/8wD/+AD//gD//wD7/wD2/wDw/wDr/wDl/wDg/wDa/wDV/wDQ/wDK/wDF/wC/'
    ),
    'viridis_reverse': (
        '/ecl++cj+OYh9uYg9OYe8eUd7+Uc7OUb6uUa5+QZ5eQZ4uQY3+MY3eMY2uMZ2OIZ1eIa0uIb0OEczeEd'
        'yuEfyOAgxeAhwt8jwN8lvd8mut4ouN4ptd4rst0tsN0vrdwwqtwyqNs0pds2oto3oNo5ndk7m9k8mNg+'
        'ldhAk9dBkNdDjtZFi9ZGidVIhtVJhNRLgdNNf9NOfNJQetFRd9FTddBUc9BWcM9Xbs5YbM1aac1bZ8xc'
        'ZcteY8tfYMpgXsliXMhjWshkWMdlVsZnVMVoUsVpUMRqTsNrTMJsSsFtSMFuRsBvRL9wQr5xQL1yP7xz'
        'Pbx0O7t1Orp2OLl3N7h4Nbd5NLZ5MrZ6MbV7L7R8LrN8LbJ9LLF+KrB/Ka9/KK6AJ62BJq2BJayCJauC'
        'JKqDI6mDIqiEIqeFIaaFIaWFIKSGIKOGH6KHH6GHH6GIH6CIH5+IH56JHp2JHpyJHpuKH5qKH5mKH5iL'
        'H5eLH5aLH5WLH5SMIJOMIJKMIJKMIZGMIZCNIY+NIY6NIo2NIoyNIouNI4qNI4mOI4iOJIeOJIaOJYWO'
        'JYSOJYOOJoKOJoKOJoGOJ4COJ3+OJ36OKH2OKHyOKXuOKXqOKXmOKniOKneOKnaOK3WOK3SOLHOOLHKO'
        'LHGOLXGOLXCOLm+OLm6OLm2OL2yOL2uOMGqOMGmOMWiOMWeOMWaOMmWOMmSOM2ONM2KNNGGNNGCNNV+N'
        'NV6NNl2NNlyNN1uNN1qMOFmMOFiMOVaMOVWMOlSMOlOLO1KLO1GLPFCLPE+KPU6KPU2KPkyKPkqJPkmJ'
        'P0iJP0eIQEaIQEWIQUSHQUKHQkGGQkCGQj+FQz6FQz2ERDuERDqDRDmDRTiCRTeBRTWBRjSARjN/RjJ+'
        'RjB+Ry99Ry58Ry17Ryx6Ryp6SCl5SCh4SCZ3SCV2SCR1SCN0SCFzSCBxSB9wSB1vSBxuSBttSBpsSBhq'
        'SBdpSBZoSBRnRxNlRxFkRxBjRw5hRw1gRgteRgpdRghcRgdaRQVZRQRXRAJWRAFU'
    ),
    'plasma_reverse': (
        '8Pkh8Pck8fUl8fQm8vIn8/An8+4n9O0n9esn9ekm9ugm9uYm9+Ql9+Il+OEl+N8l+d0l+dwk+tok+tgk'
        '+9ck+9Uk+9Mk/NIl/NAl/M4l/M0l/csm/com/cgn/cYn/cUn/cMo/cIp/sAp/r4q/r0q/rsr/ros/rgs'
        '/rct/bUu/bQv/bIv/bEw/a8x/a4y/awz/asz/Kk0/Kg1/KY2/KU3/KM4+6I4+6E5+586+p47+pw8+ps9'
        '+Zo++Zg++Zc/+JVA+JRB95NC95FD95BE9o9E9o1F9YxG9YtH9IlI9IhJ84dK84VL8oRL8YNM8YFN8IBO'
        '8H9P735Q73xR7ntR7XpS7XlT7HdU63ZV63VW6nRX6XJX6XFY6HBZ529a525b5mxc5Wtd5Wpd5Gle42hf'
        '4mZg4mVh4WRi4GNj32Jj3mFk3l9l3V5m3F1n21xo2ltp2lpq2Vhq2Fdr11Zs1lVt1VRu1VNv1FJw01Fx'
        '0k9x0U5y0E1zz0x0zkt1zUp2zEl3zEd4y0Z5ykV6yUR6yEN7x0J8xkF9xUB+xD5/wz2AwjyBwTuCwDqD'
        'vzmEvjiFvTeGvDWHuzSIujOIuDKJtzGKtjCLtS+MtC6NsyyOsiuPsSqQsCmRriiSrSeTrCaUqySUqiOV'
        'qCKWpyGXpiCYpR+Zox6aoh2aoRuboBqcnhmdnRidnBeemhafmRWfmBSglhOhlRGhlBCikg+jkQ6jjw2k'
        'jgykjQuliwqligmliAimhwemhgamhAWngwWngQSngASofgOofQOoewKoegKoeAGodwGodQGodAGocgGo'
        'cQCobwCobgCobACoagCoaQCoZwCoZgCnZACnYwCnYQCnYAGmXgGmXAGmWwGlWQGlWAGkVgGkVQKkUwKj'
        'UQKjUAKiTgKiTAKhSwOhSQOgSAOfRgOfRAOeQwOeQQSdPwScPgScPASbOgSaOASaNwSZNQSYMwWXMQWX'
        'LwWWLgWVLAWUKgWTKAWSJgWRJAaRIgaQIAaPHQaOGwaNGQaMFgeKEweJEAeIDQiH'
    ),
    'spring_reverse': (
        '//8A//4B//0C//wD//sE//oF//kG//gH//cI//YJ//UK//QL//MM//IN//EO//AP/+8Q/+4R/+0S/+wT'
        '/+sU/+oV/+kW/+gX/+cY/+YZ/+Ua/+Qb/+Mc/+Id/+Ee/+Af/98g/94h/90i/9wj/9sk/9ol/9km/9gn'
        '/9co/9Yp/9Uq/9Qr/9Ms/9It/9Eu/9Av/88w/84x/80y/8wz/8s0/8o1/8k2/8g3/8c4/8Y5/8U6/8Q7'
        '/8M8/8I9/8E+/8A//79A/75B/71C/7xD/7tE/7pF/7lG/7hH/7dI/7ZJ/7VK/7RL/7NM/7JN/7FO/7BP'
        '/69Q/65R/61S/6xT/6tU/6pV/6lW/6hX/6dY/6ZZ/6Va/6Rb/6Nc/6Jd/6Fe/6Bf/59g/55h/51i/5xj'
        '/5tk/5pl/5lm/5hn/5do/5Zp/5Vq/5Rr/5Ns/5Jt/5Fu/5Bv/49w/45x/41y/4xz/4t0/4p1/4l2/4h3'
        '/4d4/4Z5/4V6/4R7/4N8/4J9/4F+/4B//3+A/36B/32C/3yD/3uE/3qF/3mG/3iH/3eI/3aJ/3WK/3SL'
        '/3OM/3KN/3GO/3CP/2+Q/26R/22S/2yT/2uU/2qV/2mW/2iX/2eY/2aZ/2Wa/2Sb/2Oc/2Kd/2Ge/2Cf'
        '/1+g/16h/12i/1yj/1uk/1ql/1mm/1in/1eo/1ap/1Wq/1Sr/1Os/1Kt/1Gu/1Cv/0+w/06x/02y/0yz'
        '/0u0/0q1/0m2/0i3/0e4/0a5/0W6/0S7/0O8/0K9/0G+/0C//z/A/z7B/z3C/zzD/zvE/zrF/znG/zjH'
        '/zfI/zbJ/zXK/zTL/zPM/zLN/zHO/zDP/y/Q/y7R/y3S/yzT/yvU/yrV/ynW/yjX/yfY/ybZ/yXa/yTb'
        '/yPc/yLd/yHe/yDf/x/g/x7h/x3i/xzj/xvk/xrl/xnm/xjn/xfo/xbp/xXq/xTr/xPs/xLt/xHu/xDv'
        '/w/w/w7x/w3y/wzz/wv0/wr1/wn2/wj3/wf4/wb5/wX6/wT7/wP8/wL9/wH+/wD/'
    ),
    'winter_reverse': (
        'AP+AAP6AAP2AAPyBAPuCAPqCAPmCAPiDAPeEAPaEAPWEAPSFAPOGAPKGAPGGAPCHAO+IAO6IAO2IAOyJ'
        'AOuKAOqKAOmKAOiLAOeMAOaMAOWMAOSNAOOOAOKOAOGOAOCPAN+QAN6QAN2QANyRANuSANqSANmSANiT'
        'ANeTANaUANWUANSVANOWANKWANGWANCXAM+YAM6YAM2YAMyZAMuaAMqaAMmaAMibAMecAMacAMWcAMSd'
        'AMOeAMKeAMGeAMCfAL+gAL6gAL2gALyhALuiALqiALmiALijALejALakALWkALSlALOmALKmALGmALCn'
        'AK+oAK6oAK2oAKypAKuqAKqqAKmrAKirAKesAKasAKWsAKStAKOuAKKuAKGuAKCvAJ+wAJ6wAJ2wAJyx'
        'AJuyAJqyAJmyAJizAJezAJa0AJW0AJS1AJO2AJK2AJG2AJC3AI+4AI64AI24AIy5AIu6AIq6AIm7AIi7'
        'AIe8AIa8AIW8AIS9AIO+AIK+AIG+AIC/AH/AAH7AAH3AAHzBAHvCAHrCAHnCAHjDAHfDAHbEAHXEAHTF'
        'AHPGAHLGAHHGAHDHAG/IAG7IAG3IAGzJAGvKAGrKAGnLAGjLAGfMAGbMAGXMAGTNAGPOAGLOAGHOAGDP'
        'AF/QAF7QAF3QAFzRAFvSAFrSAFnSAFjTAFfTAFbUAFXUAFTVAFPWAFLWAFHWAFDXAE/YAE7YAE3YAEzZ'
        'AEvaAEraAEnbAEjbAEfcAEbcAEXcAETdAEPeAELeAEHeAEDfAD/gAD7gAD3gADzhADviADriADniADjj'
        'ADfjADbkADXkADTlADPmADLmADHmADDnAC/oAC7oAC3oACzpACvqACrqACnrACjrACfsACbsACXsACTt'
        'ACPuACLuACHuACDvAB/wAB7wAB3wABzxABvyABryABnyABjzABfzABb0ABX0ABT1ABP2ABL2ABH2ABD3'
        'AA/4AA74AA34AAz5AAv6AAr6AAn7AAj7AAf8AAb8AAX8AAT9AAP+AAL+AAH+AAD/'
    ),
    'cool': (
        'AP//Af7/Av3/A/z/BPv/Bfr/Bvn/B/j/CPf/Cfb/CvX/C/T/DPP/DfL/DvH/D/D/EO//Ee7/Eu3/E+z/'
        'FOv/Fer/Fun/F+j/GOf/Geb/GuX/G+T/HOP/HeL/HuH/H+D/IN//Id7/It3/I9z/JNv/Jdr/Jtn/J9j/'
        'KNf/Kdb/KtX/K9T/LNP/LdL/LtH/L9D/MM//Mc7/Ms3/M8z/NMv/Ncr/Nsn/N8j/OMf/Ocb/OsX/O8T/'
        'PMP/PcL/PsH/P8D/QL//Qb7/Qr3/Q7z/RLv/Rbr/Rrn/R7j/SLf/Sbb/SrX/S7T/TLP/TbL/TrH/T7D/'
        'UK//Ua7/Uq3/U6z/VKv/Var/Vqn/V6j/WKf/Wab/WqX/W6T/XKP/XaL/XqH/X6D/YJ//YZ7/Yp3/Y5z/'
        'ZJv/ZZr/Zpn/Z5j/aJf/aZb/apX/a5T/bJP/bZL/bpH/b5D/cI//cY7/co3/c4z/dIv/dYr/don/d4j/'
        'eIf/eYb/eoX/e4T/fIP/fYL/foH/f4D/gH//gX7/gn3/g3z/hHv/hXr/hnn/h3j/iHf/iXb/inX/i3T/'
        'jHP/jXL/jnH/j3D/kG//kW7/km3/k2z/lGv/lWr/lmn/l2j/mGf/mWb/mmX/m2T/nGP/nWL/nmH/n2D/'
        'oF//oV7/ol3/o1z/pFv/pVr/pln/p1j/qFf/qVb/qlX/q1T/rFP/rVL/rlH/r1D/sE//sU7/sk3/s0z/'
        'tEv/tUr/tkn/t0j/uEf/uUb/ukX/u0T/vEP/vUL/vkH/v0D/wD//wT7/wj3/wzz/xDv/xTr/xjn/xzj/'
        'yDf/yTb/yjX/yzT/zDP/zTL/zjH/zzD/0C//0S7/0i3/0yz/1Cv/1Sr/1in/1yj/2Cf/2Sb/2iX/2yT/'
        '3CP/3SL/3iH/3yD/4B//4R7/4h3/4xz/5Bv/5Rr/5hn/5xj/6Bf/6Rb/6hX/6xT/7BP/7RL/7hH/7xD/'
        '8A//8Q7/8g3/8wz/9Av/9Qr/9gn/9wj/+Af/+Qb/+gX/+wT//AP//QL//gH//wD/'
    ),
}

def colormap_rgb(name):
    """Return a (256, 3) uint8 RGB lookup table for the named colormap."""
    if name not in _TABLES:
        raise ValueError(f"Unknown colormap: {name!r}")
    return np.frombuffer(base64.b64decode(_TABLES[name]), dtype=np.uint8).reshape(256, 3).copy()

def depth_to_rgb(depths, min_depth, max_depth, colormap_name="rainbow_4_reverse"):
    """Map positive depression depths to (N, 3) uint8 RGB values on a log scale."""
    table = colormap_rgb(colormap_name)
    clamped = np.clip(np.asarray(depths, dtype=np.float64), min_depth, max_depth)
    log_min = math.log(min_depth)
    log_span = math.log(max_depth) - log_min
    score = (np.log(clamped) - log_min) / log_span
    indices = np.clip((score * 256).astype(np.int32), 0, 255)
    return table[indices]
