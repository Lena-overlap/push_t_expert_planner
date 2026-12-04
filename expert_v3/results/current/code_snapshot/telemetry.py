class ContactReports:
    """Observes completed feedback samples without rescheduling the task."""
    def __init__(self,runner,controller,task):
        self.r=runner;self.c=controller;self.task=task;self.seen={}
        if not hasattr(runner,'v3_contact_reports'):runner.v3_contact_reports=[]
    def flush(self):
        for name in ('samples','four_way_samples','rotation_samples','v5_rotation_net_samples','joint_events'):
            values=getattr(self.c,name,[])
            start=self.seen.get(name,0)
            for value in values[start:]:
                self.r.v3_contact_reports.append(dict(step=len(self.r.actions),task=self.task,source=name,feedback=value.copy()))
            self.seen[name]=len(values)
