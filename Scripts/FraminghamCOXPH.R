library(lme4)
fram_coxmodel <- coxph(Surv(TIMECVD) ~ AGE + CURSMOKE + DIABETES + educ + PREVCHD, data = fram_processed)
summary(fram_coxmodel)


#Competing Risk model
#case identifier RANDID and Timeline variable; preparation for the counts

fram_time <- with(fram_processed, ifelse(CVD== 1, TIMECVD, TIME))
fram_status <- with(fram_processed, ifelse(CVD== 1, 1, as.numeric(DEATH)))
fram_status <- factor(fram_status, levels = c("1", "2"),
                         labels = c("CVD_or_censor", "death"))
#Table for the counts
fram_count <- tibble(RANDID = fram_processed$RANDID, time = fram_time, stat = fram_status)

#Table with start, stop data for each subject
#Create time intervals from baseline and the follow-up taking into account the vital status
