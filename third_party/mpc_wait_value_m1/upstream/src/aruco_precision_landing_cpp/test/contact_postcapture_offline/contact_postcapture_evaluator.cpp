// Copyright 2026 user
// SPDX-License-Identifier: Apache-2.0
#include "contact_postcapture_evaluator.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <Eigen/Cholesky>

namespace aruco_precision_landing_cpp
{
namespace
{
using V13 = Eigen::Matrix<double, 13, 1>;

PostcaptureState unpack(const V13 & v, bool contacted)
{
  PostcaptureState s;
  s.physical.position_com_ned_m = v.head<3>();
  s.physical.velocity_com_ned_mps = v.segment<3>(3);
  s.physical.orientation_body_frd_to_ned = Eigen::Quaterniond(v(6), v(7), v(8), v(9));
  s.physical.orientation_body_frd_to_ned.normalize();
  s.omega_body_radps = v.tail<3>(); s.contacted = contacted;
  return s;
}

bool valid_parameters(const PostcaptureParameters & c)
{
  return std::isfinite(c.stiffness_npm) && c.stiffness_npm > 0. &&
    std::isfinite(c.damping_ns_pm) && c.damping_ns_pm >= 0. &&
    std::isfinite(c.friction) && c.friction >= 0. &&
    std::isfinite(c.tangent_epsilon_mps) && c.tangent_epsilon_mps > 0. &&
    std::isfinite(c.rate_time_constant_s) && c.rate_time_constant_s > 0.;
}

bool controls_valid(const TerminalNominalControl & u, const TerminalNominalControl & old)
{
  if (!TerminalNominalModel::validate_control(u) || !TerminalNominalModel::validate_control(old)) {
    return false;
  }
  const auto v = TerminalNominalModel::pack_control(u), a = TerminalNominalModel::pack_control(old);
  const Eigen::Vector4d lo(0., -1.5, -1.5, -1.5), hi(30., 1.5, 1.5, 1.5), slew(3., .15, .15, .15);
  return (v.array() >= lo.array()).all() && (v.array() <= hi.array()).all() &&
    (a.array() >= lo.array()).all() && (a.array() <= hi.array()).all() &&
    ((v - a).cwiseAbs().array() <= slew.array()).all();
}

Eigen::Vector3d angular_momentum(const PostcaptureState & s, const TerminalNominalParameters & m)
{
  return s.physical.orientation_body_frd_to_ned * (m.inertia_com_body_kgm2 * s.omega_body_radps);
}

bool original_step(const PostcaptureState & s, const TerminalNominalControl & u,
  const TerminalNominalParameters & m, double dt, PostcaptureState * out, double * error)
{
  if (dt == 0.) {*out = s; *error = 0.; return true;}
  TerminalNominalState next, exact;
  if (!TerminalContinuousPlant::step(s.physical, u, m, dt, &next) ||
    !TerminalContinuousPlant::exact_zoh(s.physical, u, m, dt, &exact)) {return false;}
  *out = s; out->physical = next;
  *error = (TerminalNominalModel::pack_state(next) - TerminalNominalModel::pack_state(exact)).cwiseAbs().maxCoeff();
  return *error <= 1e-10;
}

// 原ideal-rate期间按实际原plant端点积分，隐含rate力矩只用于动量簿记。
bool pre_integral(const PostcaptureState & s, const PostcaptureState & end,
  const TerminalNominalControl & u, const TerminalNominalControl & old,
  const TerminalNominalParameters & m, const PostcaptureParameters & c,
  const TerminalSyntheticDeckParameters & motion, double t, double dt, V13 * out)
{
  out->setZero(); if (dt == 0.) {return true;}
  PostcaptureState mid; double error;
  PostcaptureEvaluation a, b, d;
  if (!original_step(s, u, m, dt*.5, &mid, &error) ||
    !ContactPostcaptureEvaluator::evaluate(s,u,old,m,c,motion,t,&a) ||
    !ContactPostcaptureEvaluator::evaluate(mid,u,old,m,c,motion,t+dt*.5,&b) ||
    !ContactPostcaptureEvaluator::evaluate(end,u,old,m,c,motion,t+dt,&d)) {return false;}
  *out = dt/6.*(a.integral_rate+4.*b.integral_rate+d.integral_rate);
  out->segment<3>(4) = m.mass_kg*(end.physical.velocity_com_ned_mps-s.physical.velocity_com_ned_mps);
  out->segment<3>(7) = angular_momentum(end,m)-angular_momentum(s,m);
  return true;
}

bool rk4_post_step(const PostcaptureState & s, const TerminalNominalControl & u,
  const TerminalNominalControl & old, const TerminalNominalParameters & m,
  const PostcaptureParameters & c, const TerminalSyntheticDeckParameters & motion,
  double t, double dt, PostcaptureState * out, V13 * integral)
{
  const auto rhs = [&](const V13 & v, double time, V13 * k, V13 * rate) {
    if (!v.allFinite() || v.segment<4>(6).norm()<1e-12) {return false;}
    PostcaptureEvaluation e;
    const auto x = unpack(v,true);
    if (!ContactPostcaptureEvaluator::evaluate(x,u,old,m,c,motion,time,&e)) {return false;}
    *k=e.derivative; *rate=e.integral_rate;
    // RK4中间q不投影进状态；只对力方向归一化，qdot使用原中间量。
    const auto raw = Eigen::Quaterniond(v(6),v(7),v(8),v(9))*
      Eigen::Quaterniond(0.,v(10),v(11),v(12));
    k->segment<4>(6) << .5*raw.w(),.5*raw.x(),.5*raw.y(),.5*raw.z();
    return k->allFinite() && rate->allFinite();
  };
  const V13 v=ContactPostcaptureEvaluator::pack(s); V13 k1,k2,k3,k4,a,b,d,e;
  if (!rhs(v,t,&k1,&a) || !rhs(v+dt*.5*k1,t+dt*.5,&k2,&b) ||
    !rhs(v+dt*.5*k2,t+dt*.5,&k3,&d) || !rhs(v+dt*k3,t+dt,&k4,&e)) {return false;}
  const V13 next=v+dt/6.*(k1+2.*k2+2.*k3+k4);
  if (!next.allFinite() || next.segment<4>(6).norm()<1e-12) {return false;}
  *out=unpack(next,true); *integral=dt/6.*(a+2.*b+2.*d+e);
  return integral->allFinite();
}

// 首轮粗步跨过其它足端入碰产生能量FAIL；保持物理/外部h，只细分实际积分。
bool post_step(const PostcaptureState & s, const TerminalNominalControl & u,
  const TerminalNominalControl & old, const TerminalNominalParameters & m,
  const PostcaptureParameters & c, const TerminalSyntheticDeckParameters & motion,
  double t, double dt, PostcaptureState * out, V13 * integral, PostcaptureStep * record,
  int depth=0)
{
  if(dt==0.){*out=s;integral->setZero();return true;}
  PostcaptureState full,mid,fine;V13 full_i,left_i,right_i;
  if(!rk4_post_step(s,u,old,m,c,motion,t,dt,&full,&full_i)||
    !rk4_post_step(s,u,old,m,c,motion,t,dt*.5,&mid,&left_i)||
    !rk4_post_step(mid,u,old,m,c,motion,t+dt*.5,dt*.5,&fine,&right_i)){return false;}
  PostcaptureEvaluation begin,half,end;
  if(!ContactPostcaptureEvaluator::evaluate(s,u,old,m,c,motion,t,&begin)||
    !ContactPostcaptureEvaluator::evaluate(mid,u,old,m,c,motion,t+dt*.5,&half)||
    !ContactPostcaptureEvaluator::evaluate(fine,u,old,m,c,motion,t+dt,&end)){return false;}
  const V13 integrated=left_i+right_i;
  V13 scales;scales<<1e-11,1e-11,1e-11,1e-8,1e-8,1e-8,
    1e-10,1e-10,1e-10,1e-10,1e-7,1e-7,1e-7;
  const double energy=std::abs(end.energy_j-begin.energy_j-integrated(10)-integrated(11)+integrated(12));
  const double ratio=std::max({((ContactPostcaptureEvaluator::pack(full)-ContactPostcaptureEvaluator::pack(fine)).cwiseAbs().cwiseQuotient(scales)).maxCoeff(),
    (full_i-integrated).cwiseAbs().maxCoeff()/1e-8,energy/1e-9});
  bool crossing=false;
  const auto changed=[](double a,double b){return (a>0.&&b<=0.)||(a<0.&&b>=0.);};
  for(int j=0;j<4;++j){crossing=crossing||changed(begin.rho[j].z(),half.rho[j].z())||changed(half.rho[j].z(),end.rho[j].z());}
  if(ratio<=1.&&(!crossing||dt<=1e-8)){
    *out=fine;*integral=integrated;record->post_dt.push_back(dt*.5);record->post_dt.push_back(dt*.5);
    // 只导出已接受的实际半步评价；不重新积分，也不把rejected trial当执行证据。
    record->dwell_points.push_back({t+dt*.5,ContactPostcaptureEvaluator::sampled_quiet(true,half,m)});
    record->dwell_points.push_back({t+dt,ContactPostcaptureEvaluator::sampled_quiet(true,end,m)});
    record->max_local_ratio=std::max(record->max_local_ratio,ratio);return true;
  }
  if(depth>=26){return false;}
  ++record->internal_rejected;
  if(!post_step(s,u,old,m,c,motion,t,dt*.5,&mid,&left_i,record,depth+1)||
    !post_step(mid,u,old,m,c,motion,t+dt*.5,dt*.5,&fine,&right_i,record,depth+1)){return false;}
  *out=fine;*integral=left_i+right_i;return true;
}
}  // namespace

std::optional<bool> ContactPostcaptureEvaluator::sampled_quiet(
  bool contacted,const PostcaptureEvaluation & e,const TerminalNominalParameters & m)
{
  if(!e.normal_force_n.allFinite()||!std::isfinite(e.normal_force_n.sum())||(e.normal_force_n.array()<0.).any()||
    !e.original.attitude_error_rad.allFinite()||!e.original.angular_rate_error_deck_radps.allFinite()||
    !std::isfinite(m.deck_half_length_x_m)||m.deck_half_length_x_m<=0.||
    !std::isfinite(m.deck_half_width_y_m)||m.deck_half_width_y_m<=0.){return std::nullopt;}
  bool quiet=contacted&&e.normal_force_n.sum()>=.02&&e.original.attitude_error_rad.norm()<=.10&&
    e.original.angular_rate_error_deck_radps.norm()<=.20;
  for(int j=0;j<4;++j){
    const auto & p=e.rho[j];const auto & v=e.relative_velocity[j];
    if(!p.allFinite()||!v.allFinite()){return std::nullopt;}
    quiet=quiet&&std::abs(p.z())<=.002&&std::abs(v.z())<=.01&&v.head<2>().norm()<=.02&&
      std::abs(p.x())<=m.deck_half_length_x_m&&std::abs(p.y())<=m.deck_half_width_y_m;
  }
  return quiet;
}

std::optional<double> ContactPostcaptureEvaluator::sampled_contact_duration_s(
  const PostcaptureStep & step,double dt_s)
{
  const double pre=step.precontact_duration_s;
  if(!step.failure.empty()||!std::isfinite(dt_s)||dt_s<=0.||dt_s>.005||
    !std::isfinite(pre)||pre<0.||pre>dt_s||
    (step.first_contact&&!step.next.contacted)||
    (!step.first_contact&&step.next.contacted&&pre!=0.)||
    (!step.next.contacted&&pre!=dt_s)){return std::nullopt;}
  return dt_s-pre;
}

bool ContactPostcaptureEvaluator::valid_identity(const PostcaptureCacheIdentity & i)
{
  return i.epoch>0 && i.epoch==i.source_epoch && i.adoption_sequence>0 && !i.source.empty() &&
    std::isfinite(i.created_time_s) && std::isfinite(i.adopted_time_s) &&
    std::isfinite(i.input_time_s) && i.created_time_s>0. &&
    i.created_time_s<=i.adopted_time_s && i.adopted_time_s<=i.input_time_s;
}

Eigen::Matrix<double,13,1> ContactPostcaptureEvaluator::pack(const PostcaptureState & s)
{
  V13 out; out.head<10>()=TerminalNominalModel::pack_state(s.physical);
  out.tail<3>()=s.omega_body_radps; return out;
}

bool ContactPostcaptureEvaluator::evaluate(const PostcaptureState & s,
  const TerminalNominalControl & u, const TerminalNominalControl & old,
  const TerminalNominalParameters & m, const PostcaptureParameters & c,
  const TerminalSyntheticDeckParameters & motion, double t, PostcaptureEvaluation * out)
{
  if (out==nullptr || !TerminalNominalModel::validate_parameters(m) ||
    !TerminalNominalModel::validate_state(s.physical) || !s.omega_body_radps.allFinite() ||
    !controls_valid(u,old) || !valid_parameters(c) || !std::isfinite(t) || t<0. ||
    (!s.contacted && (s.omega_body_radps-u.body_rate_sp_frd_radps).cwiseAbs().maxCoeff()!=0.)) {return false;}
  PostcaptureEvaluation e;
  const TerminalNominalControl actual_twist{u.collective_thrust_n,s.omega_body_radps};
  if (!TerminalContinuousPlant::evaluate(s.physical,actual_twist,old,m,motion,t,&e.original)) {return false;}
  // actual omega只用于刚体几何；原command box/slew仍以真实adopted u/old评价。
  const auto commands=TerminalNominalModel::pack_control(u), previous=TerminalNominalModel::pack_control(old);
  const Eigen::Vector4d lo(0.,-1.5,-1.5,-1.5),hi(30.,1.5,1.5,1.5),scale(30.,1.5,1.5,1.5),slew(3.,.15,.15,.15);
  for(int j=0;j<4;++j){
    e.original.path_margins[20+2*j]=(commands(j)-lo(j))/scale(j);
    e.original.path_margins[21+2*j]=(hi(j)-commands(j))/scale(j);
    e.original.path_margins[28+2*j]=1.-(commands(j)-previous(j))/slew(j);
    e.original.path_margins[29+2*j]=1.+(commands(j)-previous(j))/slew(j);
  }
  const auto & x=s.physical; const auto & deck=e.original.deck;
  const Eigen::Matrix3d r=x.orientation_body_frd_to_ned.toRotationMatrix();
  const Eigen::Matrix3d d=deck.orientation_deck_up_to_ned.toRotationMatrix();
  Eigen::Vector3d sum=Eigen::Vector3d::Zero(), torque=Eigen::Vector3d::Zero();
  double spring=0.,deck_work=0.,dissipation=0.;
  for(int j=0;j<4;++j){
    const Eigen::Vector3d arm=m.support_points_body_m[j]-m.r_bg_body_m;
    e.rho[j]=d.transpose()*(x.position_com_ned_m+r*arm-deck.position_ned_m);
    const Eigen::Vector3d material=deck.velocity_ned_mps+d*deck.angular_velocity_deck_radps.cross(
      Eigen::Vector3d(e.rho[j].x(),e.rho[j].y(),0.));
    const Eigen::Vector3d relative=x.velocity_com_ned_mps+r*s.omega_body_radps.cross(arm)-material;
    e.relative_velocity[j]=d.transpose()*relative; e.force_ned[j].setZero();
    const double gap=e.rho[j].z(),vn=e.relative_velocity[j].z();
    const bool inside=std::abs(e.rho[j].x())<=m.deck_half_length_x_m &&
      std::abs(e.rho[j].y())<=m.deck_half_width_y_m;
    if(s.contacted && inside && gap<=0.){
      const double fn=std::max(0.,-c.stiffness_npm*gap-c.damping_ns_pm*vn);
      const Eigen::Vector3d tangent(e.relative_velocity[j].x(),e.relative_velocity[j].y(),0.);
      const Eigen::Vector3d ft=-c.friction*fn*tangent/std::sqrt(tangent.squaredNorm()+
        c.tangent_epsilon_mps*c.tangent_epsilon_mps);
      e.normal_force_n(j)=fn; e.force_ned[j]=d*(ft+fn*Eigen::Vector3d::UnitZ());
      spring+=.5*c.stiffness_npm*gap*gap;
      dissipation-=e.force_ned[j].dot(relative)+c.stiffness_npm*gap*vn;
    }
    sum+=e.force_ned[j]; torque+=arm.cross(r.transpose()*e.force_ned[j]);
    deck_work+=e.force_ned[j].dot(material);
  }
  const Eigen::Vector3d iw=m.inertia_com_body_kgm2*s.omega_body_radps;
  Eigen::Vector3d servo=s.omega_body_radps.cross(iw);
  if(s.contacted){servo=m.inertia_com_body_kgm2*(u.body_rate_sp_frd_radps-s.omega_body_radps)/c.rate_time_constant_s;}
  const Eigen::Vector3d external=m.mass_kg*m.gravity_mps2*Eigen::Vector3d::UnitZ()-
    u.collective_thrust_n*r.col(2)+sum;
  e.derivative.head<3>()=x.velocity_com_ned_mps; e.derivative.segment<3>(3)=external/m.mass_kg;
  const auto qdot=x.orientation_body_frd_to_ned*Eigen::Quaterniond(0.,s.omega_body_radps.x(),
    s.omega_body_radps.y(),s.omega_body_radps.z());
  e.derivative.segment<4>(6)<<.5*qdot.w(),.5*qdot.x(),.5*qdot.y(),.5*qdot.z();
  if(s.contacted){e.derivative.tail<3>()=m.inertia_com_body_kgm2.ldlt().solve(servo+torque-s.omega_body_radps.cross(iw));}
  e.integral_rate.head<4>()=e.normal_force_n;
  e.integral_rate.segment<3>(4)=external; e.integral_rate.segment<3>(7)=r*(servo+torque);
  e.integral_rate(10)=(-u.collective_thrust_n*r.col(2)).dot(x.velocity_com_ned_mps)+servo.dot(s.omega_body_radps);
  e.integral_rate(11)=deck_work; e.integral_rate(12)=dissipation;
  e.energy_j=.5*m.mass_kg*x.velocity_com_ned_mps.squaredNorm()+.5*s.omega_body_radps.dot(iw)-
    m.mass_kg*m.gravity_mps2*x.position_com_ned_m.z()+spring;
  if(!e.derivative.allFinite() || !e.integral_rate.allFinite() || !std::isfinite(e.energy_j) ||
    e.normal_force_n.minCoeff()<0. || dissipation < -1e-10){return false;}
  *out=e;return true;
}

bool ContactPostcaptureEvaluator::step(const PostcaptureState & s, const TerminalNominalControl & u,
  const TerminalNominalControl & old, const TerminalNominalParameters & m,
  const PostcaptureParameters & c, const TerminalSyntheticDeckParameters & motion,
  double t,double dt,PostcaptureStep * out)
{
  if(out==nullptr){return false;} PostcaptureStep result;result.next=s;
  const auto failure=[&](const char * text){result.failure=text;*out=result;return false;};
  PostcaptureEvaluation initial;
  if(!std::isfinite(dt)||dt<=0.||dt>.005||!evaluate(s,u,old,m,c,motion,t,&initial)){
    return failure("INVALID_INPUT");}
  if(s.contacted){
    if(!post_step(s,u,old,m,c,motion,t,dt,&result.next,&result.integrals,&result)){return failure("NUMERICAL_POSTCONTACT_FAILURE");}
    *out=result;return true;
  }
  if(*std::min_element(initial.original.gap_m.begin(),initial.original.gap_m.end())<=0.){
    return failure("INITIAL_STATE_ALREADY_TOUCHING");}
  PostcaptureState endpoint;double exact_error;
  if(!original_step(s,u,m,dt,&endpoint,&exact_error)){return failure("ORIGINAL_PLANT_FAILURE");}
  result.exact_error=exact_error;
  const auto at=[&](double offset,PostcaptureState * state,PostcaptureEvaluation * eval){
    double error;
    return original_step(s,u,m,offset,state,&error) && evaluate(*state,u,old,m,c,motion,t+offset,eval);
  };
  double left=0.,right=0.; bool unresolved=false;
  std::function<bool(double,double,int)> locate=[&](double a,double b,int depth){
    PostcaptureState xa,xb;PostcaptureEvaluation ea,eb;
    if(!at(a,&xa,&ea)||!at(b,&xb,&eb)){unresolved=true;return false;}
    const double ga=*std::min_element(ea.original.gap_m.begin(),ea.original.gap_m.end());
    const double gb=*std::min_element(eb.original.gap_m.begin(),eb.original.gap_m.end());
    if(ga>0.&&gb<=0.&&b-a<=dt/16.){left=a;right=b;return true;}
    std::array<double,20> bound;
    if(ga>0.&&gb>0.&&TerminalContinuousPlant::interval_lower_bounds(xa.physical,xb.physical,u,m,motion,t+a,b-a,&bound)){
      double gap_lower=bound[0];for(int j=1;j<4;++j){gap_lower=std::min(gap_lower,bound[5*j]);}
      if(gap_lower>0.){return false;}
    }
    if(depth>=20){
      // 静态零rate且竖直速度非负并增长时，原RK4各竖直正项保持单调；
      // 末端原gap严格正即可排除本叶，无需减小原数值比较预算或提前宣布接触。
      if(ga>0.&&gb>0.&&motion.motion==TerminalSyntheticDeckMotion::kStatic&&
        (u.body_rate_sp_frd_radps.array()==0.).all()&&
        s.physical.velocity_com_ned_mps.z()>=0.&&
        xa.physical.orientation_body_frd_to_ned.coeffs()==xb.physical.orientation_body_frd_to_ned.coeffs()&&
        xa.physical.velocity_com_ned_mps.z()>=0.&&
        xb.physical.velocity_com_ned_mps.z()>xa.physical.velocity_com_ned_mps.z()){return false;}
      unresolved=true;return false;
    }
    const double mid=(a+b)*.5;
    if(locate(a,mid,depth+1)){return true;}
    return !unresolved && locate(mid,b,depth+1);
  };
  if(!locate(0.,dt,0)){
    if(unresolved){return failure("UNRESOLVED_FIRST_CONTACT_INTERVAL");}
    result.next=endpoint;result.precontact_duration_s=dt;
    if(!pre_integral(s,endpoint,u,old,m,c,motion,t,dt,&result.integrals)){return failure("PRECONTACT_INTEGRAL_FAILURE");}
    *out=result;return true;
  }
  while(right-left>1e-12){
    const double mid=(left+right)*.5;PostcaptureState x;PostcaptureEvaluation e;
    if(!at(mid,&x,&e)){return failure("EVENT_ROOT_FAILURE");}
    if(*std::min_element(e.original.gap_m.begin(),e.original.gap_m.end())<=0.){right=mid;}else{left=mid;}
  }
  PostcaptureEvaluation event;
  if(!at(right,&result.event_state,&event)){return failure("EVENT_STATE_FAILURE");}
  result.event_time_s=t+right;result.precontact_duration_s=right;result.first_contact=true;
  result.event_foot=static_cast<int>(std::min_element(event.original.gap_m.begin(),event.original.gap_m.end())-event.original.gap_m.begin());
  const auto & rho=event.rho[result.event_foot];
  if(std::abs(rho.x())>m.deck_half_length_x_m||std::abs(rho.y())>m.deck_half_width_y_m){return failure("OUTSIDE_DECK_FIRST_CROSSING");}
  if(event.relative_velocity[result.event_foot].z()>=0.){return failure("NONCLOSING_EVENT");}
  V13 before,after;
  if(!pre_integral(s,result.event_state,u,old,m,c,motion,t,right,&before)){return failure("EVENT_INTEGRAL_FAILURE");}
  result.event_state.contacted=true;
  if(!post_step(result.event_state,u,old,m,c,motion,t+right,dt-right,&result.next,&after,&result)){
    return failure("EVENT_POSTCONTACT_FAILURE");}
  result.integrals=before+after;*out=result;return true;
}
}  // namespace aruco_precision_landing_cpp
