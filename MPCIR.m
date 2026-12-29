
set(0,'DefaultFigureColormap',jet);

clc;
load(''); % load object_DTV
load('');% load object_HDTV


n_proj = 208; 
n_iter = 400;  
N = 64;       
n_polar = 18; 

len_proj=3*sqrt(2);
bandwidth=0.08; 

tx_factor=0.5;
ty_factor=0.85; %0.85
tz_factor=0.75;
t_factor=0.45;

[GX,GY,GZ] = GetAngleVector(n_polar,n_polar);

%Parameters
LA = compute_tau_3D_fun_POCS_MSPS(N,GX,GY,GZ); 
[L1,L2,L3,L] = compute_L_for_D_3D_fun(N); 
v_x = LA/L1;
v_y = LA/L2;
v_z = LA/L3;
v = LA/L;

c=0.5; 

lamda = 0.000001; % you may let it to be 0.1, 1 and 10，
factor = 2.5;  % 
v_x = factor*v_x;
v_y = factor*v_y;
v_z = factor*v_z;
v = factor*v;

% high_order prior image
projection_HDTV= FP_3D_GPU(object_HDTV,GX,GY,GZ);

projection_DTV=FP_3D_GPU(object_DTV,GX,GY,GZ);


% set up the model parameter

load('D:\Dr\four\208\test\object_truth\915_reference.mat');  %load mat_recFXD

object_truth = mat_recFXD;

projection= FP_3D_GPU(object_truth,GX,GY,GZ);

tau=1/(n_proj+6*v);
delta = 1/N/N; 
delta1 = 1/2/v_x; %
delta2 = 1/2/v_y; %
delta3 = 1/2/v_z; % 
delta4 = 1/2/v;   %   1/2/v;
delta_all = 1/2/v;


TV_truth_x=D1f_3D(permute(flip(object_truth, 2), [3,2,1])); 
TV_truth_x=sum(sum(sum(abs(TV_truth_x)))); 
tx=tx_factor*TV_truth_x;

TV_truth_y=D2f_3D(permute(flip(object_truth, 2), [3,2,1]));
TV_truth_y=sum(sum(sum(abs(TV_truth_y))));
ty=ty_factor*TV_truth_y;

TV_truth_z=D3f_3D(permute(flip(object_truth, 2), [3,2,1]));
TV_truth_z=sum(sum(sum(abs(TV_truth_z))));
tz=tz_factor*TV_truth_z;

TV_truth=qiao_TV_3D(permute(flip(object_truth, 2), [3,2,1]));
TV_truth=sum(sum(sum(abs(TV_truth))));
t=t_factor*TV_truth;

load('') % object_DL

%Initial value
p=zeros(N,n_proj);
q1=zeros(N,N,N);
q2=q1;
q3=q1;
q4=q1;

object=q1;
object0=q1;
t1 = q1;

w = 20; 
beta = 0.5;  
k = beta * norm(object_DL(:)); 

one_object=ones(N,N,N);

% 
error=0;
data_error=error;
TV_x=error;
nRMSE= error;
NDE= error;
PCC= error;

figure;
tic;
for ii=1:n_iter
        
       
       p=(p+delta*(FP_3D_GPU(object0,GX,GY,GZ)-(c*projection_DTV + (1-c)*projection_HDTV)))/(1+delta/lamda);  %
       
       a1=q1+0.5*D1f_3D(object0);
       m=abs(a1)*2*v_x; 
       s=ProjectOntoL1Ball(m,v_x*tx);   
       q1(m~=0)=a1(m~=0).*(one_object(m~=0)-delta1*s(m~=0)./((m(m~=0)*delta1)));

       a2=q2+0.5*D2f_3D(object0);
       m=abs(a2)*2*v_y;  
       s=ProjectOntoL1Ball(m,v_y*ty);   
       q2(m~=0)=a2(m~=0).*(one_object(m~=0)-delta2*s(m~=0)./((m(m~=0)*delta2)));
    
       a3=q3+0.5*D3f_3D(object0); 
       m=abs(a3)*2*v_z; 
       s=ProjectOntoL1Ball(m,v_z*tz); 
       q3(m~=0)=a3(m~=0).*(one_object(m~=0)-delta3*s(m~=0)./((m(m~=0)*delta3)));

       a4=q4+w*delta4*(object0-object_DL);
       q4=max(norm(reshape(a4,[],1),2)-w*delta4*k,0)*a4./norm(reshape(a4,[],1),2); 

       object1=object-tau*BP_3D_GPU_full(p,GX,GY,GZ) - tau*v_x*D1Tf_3D(q1)- tau*v_y*D2Tf_3D(q2) - tau*v_z*D3Tf_3D(q3)- tau*w*q4; 
        
 
  object_step=object1-object;
  object=object1; % object 
  object0=object+object_step;
   
  TV_x(ii)=sum(sum(sum(abs(D1f_3D(object))))); % TV at x direction.

  b=FP_3D_GPU(object,GX,GY,GZ)-projection;
  NDE(ii) = norm(b(:))/norm(projection(:));
  data_error(ii)=norm(b(:))/sqrt(N*n_proj); 
  
  object_old=object;

  % object = flip(object, 2); % flip y axis  % 
  % object = permute(object, [3,2,1]); % change x and z
  
  nRMSE(ii)=sqrt(mean(mean(mean((object-object_truth).^2))))/sqrt(mean(mean(mean((object_truth).^2))));
       
  coverance=cov(object(:),object_truth(:));
  PCC(ii)=abs(coverance(1,2))/(sqrt(coverance(1,1))*sqrt(coverance(2,2)));

   subplot(2,4,1)
   imagesc(flip(squeeze(object_truth(:,N/2,:)),1));

   subplot(2,4,2)
   imagesc(flip(squeeze(object(:,N/2,:)),1));
   title(num2str(ii));

   subplot(2,4,3)
   set(gca,'FontSize',15);
   plot(1:N,squeeze(object_truth(:,N/2,N/2)),'k',1:N,squeeze(object(:,N/2,N/2)),'--r');
   xlabel('The voxel position')
   ylabel('The voxel value')
  
   subplot(2,4,4)
    set(gca,'FontSize',15);
    plot(1:N,squeeze(object_truth(:,N/4,N/2)),'k',1:N,squeeze(object(:,N/4,N/2)),'--r');
    xlabel('The voxel position')
    ylabel('The voxel value')

    subplot(2,4,5)
    set(gca,'FontSize',15);
    semilogy(nRMSE);
    % title('object error')
    xlabel('The iteration index');
    ylabel('nRMSE')

    subplot(2,4,6)
    set(gca,'FontSize',15);
    semilogy(NDE);
    xlabel('The iteration index');
    ylabel('NDE');
    
    subplot(2,4,7)
    set(gca,'FontSize',15);
    semilogy(PCC);
    xlabel('The iteration index');
    ylabel('PCC');

    subplot(2,4,8)
    set(gca,'FontSize',15);
    semilogy(tx*ones(length(TV_x),1),'r'); 
    hold on;
    plot(TV_x,'b'); 
    hold off;
    % title('TV trend')
    xlabel('The iteration index');
    ylabel('The TV_x value');

   object=object_old;

   drawnow;
end

toc;

save (['w_',num2str(w),'_beta_',num2str(beta),'_N_',num2str(N),'_n_proj_',num2str(n_proj),'_ii_',num2str(ii),'_lamda_',num2str(lamda),'_factor_',num2str(factor),'_tx_factor_',num2str(tx_factor),'_ty_factor_',num2str(ty_factor),'_tz_factor_',num2str(tz_factor),'_c_',num2str(c),'.mat']);
saveas(gcf,['w_',num2str(w),'_beta_',num2str(beta),'_N_',num2str(N),'_n_proj_',num2str(n_proj),'_ii_',num2str(ii),'_lamda_',num2str(lamda),'_factor_',num2str(factor),'_tx_factor_',num2str(tx_factor),'_ty_factor_',num2str(ty_factor),'_tz_factor_',num2str(tz_factor),'_c_',num2str(c),'.fig']);








