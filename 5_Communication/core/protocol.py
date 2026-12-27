import hmac, hashlib

def sign(key, payload, direction='req'):
    if len(key)!=32: raise ValueError('32-byte key required')
    data=payload.encode('ascii')
    packet=hmac.new(key,b'OBS1WIFI_V1/'+direction.encode()+b'/'+data,hashlib.sha256).hexdigest().encode()+b' '+data
    if len(packet)>176: raise ValueError('packet too long')
    return packet

def verify(key, packet):
    if len(packet)>176: raise ValueError('packet too long')
    payload=packet[65:].decode('ascii')
    if not hmac.compare_digest(packet,sign(key,payload,'resp')): raise ValueError('invalid response MAC')
    return payload
