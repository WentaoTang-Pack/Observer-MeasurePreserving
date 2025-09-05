function out = wendland(r, width_x) % dx = 3, k = 1 --> l = 3, s = 3
if nargin < 2
    width_x = 1;
end
rr = max(1 - r/width_x, 0); 
out = 5*rr.^4 - 4*rr.^5;
end