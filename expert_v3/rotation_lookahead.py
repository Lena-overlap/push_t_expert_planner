"""Two-contact candidate ranking for a fixed target angle."""
import numpy as np
import geometry as g
import rotation_controller as rc


def forecast_stroke(center, heading, remaining, tool_face, speed, motion):
    sweep = np.sign(remaining)*min(abs(remaining), abs(speed)*.075)
    dest, _, tip = rc.arc_forecast(center, heading, sweep, motion/abs(speed), tool_face)
    edge = np.maximum(np.maximum(rc.LOW + .045 - tip, tip - (rc.HIGH - .045)), 0.)
    penalty = 4.*np.max(edge) + .45*np.linalg.norm(dest)
    return dest, heading+sweep, remaining-sweep, penalty


def pick(pos, yaw, angle, eef, target, blocked, response, target_yaw):
    choices = []
    for face in rc.CONTACTS:
        if face.name in blocked:
            continue
        point, normal = rc.face_world(face,pos,yaw)
        approach = point - rc.APPROACH_GAP * normal
        if np.any(approach < rc.LOW) or np.any(approach > rc.HIGH):
            continue
        rate, direction = response.get(face.name,(rc.local_lever(face)/.0035, np.asarray(face.normal)))
        if rate*angle <= 0 or abs(rate)<1:
            continue
        end, centers, tools = rc.arc_forecast(pos,yaw,angle,np.asarray(direction)/abs(rate),face)
        safe = rc.arc_safe(centers,tools)

        length = np.linalg.norm(np.diff(centers,axis=0),axis=1).sum()
        residual = rc.rotation_2d(-target_yaw) @ (target-end)
        cost = length + np.linalg.norm(residual) + .1*np.linalg.norm(eef[:2]-approach)
        forecast = dict(forecast_workspace_ok=safe,forecast_cost=cost,
                        forecast_x_error_m=residual[0],forecast_y_error_m=residual[1])
        stop, heading, remaining, penalty = forecast_stroke(pos,yaw,angle,face,rate,np.asarray(direction))
        future = []
        if abs(remaining) > .04:
            for nxt in rc.CONTACTS:
                speed, motion = response.get(nxt.name,(rc.local_lever(nxt)/.0035,np.asarray(nxt.normal)))
                if speed*remaining <= 0 or abs(speed)<1 or nxt.name in blocked:
                    continue
                pt, n = rc.face_world(nxt,stop,heading)
                pre = pt-rc.APPROACH_GAP*n
                if np.any(pre<rc.LOW) or np.any(pre>rc.HIGH):
                    continue
                dest, _, _, risk = forecast_stroke(stop,heading,remaining,nxt,speed,np.asarray(motion))
                future.append(risk + np.linalg.norm(dest-target) + .04/abs(speed))
        rank = penalty + .35*np.linalg.norm(stop-target) + min(future,default=0. if abs(remaining)<=.04 else 1.) + .025/abs(rate)
        distance = np.linalg.norm(pos-target)
        growth = np.linalg.norm(stop-target) - distance
        if distance > .075 and abs(angle) <= np.deg2rad(35):
            rank += 2.*max(0., growth-.010)
        choices.append(((rank,cost),face,approach,forecast))
    return min(choices,key=lambda x:x[0]) if choices else None


