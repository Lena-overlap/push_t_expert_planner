"""Versioned S contacts; preserve round_01 IDs 0..11."""
import numpy as np
from s_environment import contacts

def all_contacts():
    return contacts()+[(np.array(p),np.array(n)) for p,n in [
        ((-.040,.060),(0.,-1.)), ((.040,.060),(0.,-1.)),
        ((-.040,-.060),(0.,1.)), ((.040,-.060),(0.,1.))]]

def coverage(entries):
    result=[]
    for b in range(4):
        good=[e for e in entries if e['yaw_bin']==b and e.get('reliable')]
        result.append(dict(yaw_bin=b,
            ccw=[e['contact_id'] for e in good if e['response_per_m_eef'][2]>1.],
            cw=[e['contact_id'] for e in good if e['response_per_m_eef'][2]<-1.]))
    return result
